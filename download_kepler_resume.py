import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import lightkurve as lk
import warnings
import shutil

warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

LOG_PATH = "kepler_resume.log"


# ----------------------------------------------------------
# Funciones auxiliares
# ----------------------------------------------------------

def load_resume_log():
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}


def save_resume_log(log_data):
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
    """Elimina NaNs, suaviza y normaliza la curva."""
    lc = lc.remove_nans()
    try:
        lc = lc.flatten(window_length=401, polyorder=2)
    except Exception:
        pass
    return lc.normalize()


# ----------------------------------------------------------
# Descarga de un target Kepler
# ----------------------------------------------------------

def process_target(group, base_outdir="dataset", resume_data=None):
    kepid = str(group["kepid"].iloc[0]).strip()
    hostname = f"KIC {kepid}"
    safe_host = hostname.replace(" ", "")

    # 🔧 CLAVE ÚNICA para identificar este target
    target_key = f"TARGET_{kepid}"
    
    # ✅ Si este target ya fue procesado completamente, saltar
    if resume_data.get(target_key) == "completed":
        return []

    saved = []

    try:
        search = lk.search_lightcurve(hostname, mission="Kepler")

        if len(search) == 0:
            print(f"⚠️ No hay curvas disponibles para {hostname}")
            resume_data[target_key] = "no_data"
            save_resume_log(resume_data)
            return []

        # --- Descarga principal ---
        try:
            results = search.download_all()
            fallback_used = False
        except Exception as e:
            error_msg = str(e).lower()
            
            # Si el error es por archivos corruptos, limpiar caché y reintentar
            if "corrupt" in error_msg or "not recognized" in error_msg:
                print(f"🔄 Archivo corrupto detectado para {hostname}, limpiando caché...")
                clear_lightkurve_cache()
                
                # Reintentar descarga después de limpiar
                try:
                    results = search.download_all()
                    fallback_used = False
                    print(f"✅ Reintento exitoso para {hostname}")
                except Exception as e2:
                    print(f"⚠️ Error tras limpiar caché para {hostname}: {e2}")
                    # Intentar fallback
                    try:
                        results = search.download()
                        fallback_used = True
                        print(f"↩️ Fallback exitoso: {hostname} descargado con .download()")
                    except Exception as e3:
                        print(f"❌ Fallback falló para {hostname}: {e3}")
                        resume_data[target_key] = "failed"
                        save_resume_log(resume_data)
                        return []
            else:
                # Error normal, intentar fallback
                print(f"⚠️ Error con download_all() para {hostname}: {e}")
                try:
                    results = search.download()
                    fallback_used = True
                    print(f"↩️ Fallback exitoso: {hostname} descargado con .download()")
                except Exception as e2:
                    print(f"❌ Fallback falló para {hostname}: {e2}")
                    resume_data[target_key] = "failed"
                    save_resume_log(resume_data)
                    return []

    except Exception as e:
        print(f"❌ No se pudo buscar {hostname}: {e}")
        resume_data[target_key] = "failed"
        save_resume_log(resume_data)
        return []

    if results is None:
        print(f"⚠️ No hay curvas disponibles para {hostname}")
        resume_data[target_key] = "no_data"
        save_resume_log(resume_data)
        return []

    # --- Si se usó fallback (.download), results ya es una curva ---
    if fallback_used:
        lc = preprocess_lc(results)
        meta = lc.meta
        quarter = meta.get("quarter", "UNK")

        for _, row in group.iterrows():
            planet_name = str(row.get("kepler_name", "")).strip()
            if planet_name == "" or planet_name.lower() == "nan":
                planet_name = f"{kepid}"
            planet_name_clean = planet_name.replace(" ", "").replace("-", "")

            label = str(row["koi_disposition"]).strip().upper()
            period = row["koi_period"]
            t0 = row["koi_time0bk"]
            duration = row["koi_duration"]

            outdir = os.path.join(base_outdir, "Kepler", label)
            os.makedirs(outdir, exist_ok=True)

            fname = f"{safe_host}_{planet_name_clean}_Q{quarter}.npz"
            fpath = os.path.join(outdir, fname)

            # Si el archivo ya existe, verificar si está marcado como completo
            if os.path.exists(fpath) and resume_data.get(fname) == "done":
                saved.append(fpath)
                continue
            
            # Si existe pero no está marcado, eliminarlo para reescribir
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
                    planet_name=planet_name_clean,
                    period=period,
                    t0=t0,
                    duration=duration,
                    label=label,
                    quarter=quarter
                )
                resume_data[fname] = "done"
                save_resume_log(resume_data)
                saved.append(fpath)
            except Exception as e:
                print(f"⚠️ Error guardando {fname}: {e}")

        # Marcar target completo
        resume_data[target_key] = "completed"
        save_resume_log(resume_data)
        return saved

    # --- Si fue descarga múltiple (download_all), iterar normalmente ---
    for lc_raw in results:
        if lc_raw is None:
            continue

        lc = preprocess_lc(lc_raw)
        meta = lc.meta
        quarter = meta.get("quarter", "UNK")

        for _, row in group.iterrows():
            planet_name = str(row.get("kepler_name", "")).strip()
            if planet_name == "" or planet_name.lower() == "nan":
                planet_name = f"{kepid}"
            planet_name_clean = planet_name.replace(" ", "").replace("-", "")

            label = str(row["koi_disposition"]).strip().upper()
            period = row["koi_period"]
            t0 = row["koi_time0bk"]
            duration = row["koi_duration"]

            outdir = os.path.join(base_outdir, "Kepler", label)
            os.makedirs(outdir, exist_ok=True)

            fname = f"{safe_host}_{planet_name_clean}_Q{quarter}.npz"
            fpath = os.path.join(outdir, fname)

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
                    planet_name=planet_name_clean,
                    period=period,
                    t0=t0,
                    duration=duration,
                    label=label,
                    quarter=quarter
                )
                resume_data[fname] = "done"
                save_resume_log(resume_data)
                saved.append(fpath)
            except Exception as e:
                print(f"⚠️ Error guardando {fname}: {e}")

    # ✅ Marcar este target como completado
    resume_data[target_key] = "completed"
    save_resume_log(resume_data)
    
    return saved


# ----------------------------------------------------------
# Ejecución principal
# ----------------------------------------------------------

def build_kepler(csv_path, outdir="dataset"):
    df = pd.read_csv(csv_path, comment="#", sep=",", engine="python", on_bad_lines="skip")
    resume_data = load_resume_log()

    print("\n🚀 Descargando curvas Kepler (resumible con fallback automático)…")
    saved_all = []

    total_targets = df["kepid"].nunique()
    completed = sum(1 for k in resume_data.keys() if k.startswith("TARGET_") and resume_data[k] == "completed")
    print(f"📊 Progreso: {completed}/{total_targets} targets completados")

    for kepid, group in tqdm(df.groupby("kepid"), total=total_targets):
        # ✅ Verificar si este target específico ya está completo
        target_key = f"TARGET_{str(kepid).strip()}"
        if resume_data.get(target_key) == "completed":
            continue

        saved_all.extend(process_target(group, outdir, resume_data))

    print(f"\n✅ Total Kepler guardados: {len(saved_all)}")
    print(f"📂 Carpeta de salida: {os.path.join(outdir, 'Kepler')}")
    print(f"💾 Progreso guardado en: {LOG_PATH}")
    return saved_all


if __name__ == "__main__":
    build_kepler("kepler_1.csv", outdir="dataset")