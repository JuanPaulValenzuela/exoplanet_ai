import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import lightkurve as lk
import warnings
import shutil

warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

LOG_PATH = "tess_resume.log"


# ----------------------------------------------------------
# Funciones auxiliares
# ----------------------------------------------------------

def load_resume_log():
    """Carga el estado previo de descarga (si existe)."""
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}


def save_resume_log(log_data):
    """Guarda el progreso actual en disco."""
    with open(LOG_PATH, "w") as f:
        json.dump(log_data, f, indent=2)


def clear_lightkurve_cache():
    """Limpia el caché corrupto de lightkurve."""
    cache_dir = os.path.expanduser("~/.lightkurve/cache")
    if os.path.exists(cache_dir):
        try:
            print(f"🧹 Limpiando caché corrupto en {cache_dir}")
            shutil.rmtree(cache_dir)
            print("✅ Caché limpiado")
        except Exception as e:
            print(f"⚠️ No se pudo limpiar caché: {e}")


def preprocess_lc(lc):
    lc = lc.remove_nans()
    try:
        lc = lc.flatten(window_length=401, polyorder=2)
    except Exception:
        pass
    return lc.normalize()


# Mapeo TFOPWG → etiquetas IA
def disposition_to_label(d):
    if pd.isna(d):
        return None
    d = d.strip().upper()
    if d in ["CP", "KP"]:
        return "CONFIRMED"
    if d in ["PC", "APC"]:
        return "CANDIDATE"
    if d in ["FP", "FA"]:
        return "FALSE POSITIVE"
    return None


def process_target(group, base_outdir="dataset", resume_data=None):
    tic_id = str(group["TIC ID"].iloc[0]).strip()
    hostname = f"TIC {tic_id}"
    safe_host = hostname.replace(" ", "")

    # 🔧 CLAVE ÚNICA para identificar este target
    target_key = f"TARGET_{tic_id}"
    
    # ✅ Si este target ya fue procesado completamente, saltar
    if resume_data.get(target_key) == "completed":
        return []

    # --- Detección automática de número de sectores ---
    try:
        search = lk.search_tesscut(hostname)
        if len(search) == 0:
            print(f"⚠️ No hay curvas de TESS para {hostname}")
            resume_data[target_key] = "no_data"
            save_resume_log(resume_data)
            return []
        
        # Intentar descarga
        try:
            if len(search) == 1:
                results = [search.download()]
            else:
                results = search.download_all()
        except Exception as e:
            error_msg = str(e).lower()
            
            # Si el error es por archivos corruptos, limpiar caché y reintentar
            if "corrupt" in error_msg or "not recognized" in error_msg:
                print(f"🔄 Archivo corrupto detectado para {hostname}, limpiando caché...")
                clear_lightkurve_cache()
                
                # Reintentar descarga después de limpiar
                try:
                    if len(search) == 1:
                        results = [search.download()]
                    else:
                        results = search.download_all()
                    print(f"✅ Reintento exitoso para {hostname}")
                except Exception as e2:
                    print(f"❌ Error tras limpiar caché para {hostname}: {e2}")
                    resume_data[target_key] = "failed"
                    save_resume_log(resume_data)
                    return []
            else:
                print(f"❌ Error descargando {hostname}: {e}")
                resume_data[target_key] = "failed"
                save_resume_log(resume_data)
                return []
                
    except Exception as e:
        print(f"⚠️ Error buscando {hostname}: {e}")
        resume_data[target_key] = "failed"
        save_resume_log(resume_data)
        return []

    saved = []

    for item in results:
        if item is None:
            continue

        try:
            lc_raw = item.to_lightcurve()
        except Exception:
            print(f"⚠️ No se pudo hacer to_lightcurve en {hostname}")
            continue

        lc = preprocess_lc(lc_raw)
        meta = item.meta
        sector = meta.get("sector", "UNK")

        for _, row in group.iterrows():
            planet_name = str(row["TOI"]).strip()
            safe_planet = planet_name.replace(" ", "")
            label = disposition_to_label(row["TFOPWG Disposition"])
            if label is None:
                continue

            period = row["Period (days)"]
            duration = row["Duration (hours)"]
            t0 = row["Transit Epoch (BJD)"] - 2457000.0  # ✅ BTJD

            outdir = os.path.join(base_outdir, "TESS", label)
            os.makedirs(outdir, exist_ok=True)

            fname = f"{safe_host}_{safe_planet}_S{sector}.npz"
            fpath = os.path.join(outdir, fname)

            # --- Reanudación segura ---
            if os.path.exists(fpath) and resume_data.get(fname) == "done":
                saved.append(fpath)
                continue

            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except Exception:
                    pass

            try:
                np.savez_compressed(
                    fpath,
                    time=lc.time.value.astype(np.float32),
                    flux=lc.flux.value.astype(np.float32),
                    hostname=hostname,
                    planet_name=planet_name,
                    period=period,
                    t0=t0,
                    duration=duration,
                    label=label,
                    sector=sector
                )
                saved.append(fpath)
                resume_data[fname] = "done"
                save_resume_log(resume_data)
            except Exception as e:
                print(f"⚠️ Error guardando {fname}: {e}")

    # ✅ Marcar este target como completado
    resume_data[target_key] = "completed"
    save_resume_log(resume_data)
    
    return saved


def build_tess(csv_path, outdir="dataset"):
    df = pd.read_csv(csv_path, comment="#", skiprows=1, sep=",", engine="python", on_bad_lines="skip")
    resume_data = load_resume_log()

    print("\n🚀 Descargando curvas TESS (resumible y automática)…")
    saved_all = []

    total_targets = df["TIC ID"].nunique()
    completed = sum(1 for k in resume_data.keys() if k.startswith("TARGET_") and resume_data[k] == "completed")
    print(f"📊 Progreso: {completed}/{total_targets} targets completados")

    for tic, group in tqdm(df.groupby("TIC ID"), total=total_targets):
        # ✅ Verificar si este target específico ya está completo
        target_key = f"TARGET_{str(tic).strip()}"
        if resume_data.get(target_key) == "completed":
            continue

        saved_all.extend(process_target(group, outdir, resume_data))

    print(f"\n✅ Total TESS guardados: {len(saved_all)}")
    print(f"📂 Ubicación: {os.path.join(outdir, 'TESS')}")
    print(f"💾 Progreso guardado en: {LOG_PATH}")
    return saved_all


# ----------------------------------------------------------
if __name__ == "__main__":
    build_tess("tess_1.csv", outdir="dataset")