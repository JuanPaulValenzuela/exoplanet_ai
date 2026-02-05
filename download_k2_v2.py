import os
import argparse
import pandas as pd
import numpy as np
import lightkurve as lk

# -------------------------------
# Configuración
# -------------------------------
OUTPUT_DIR = "K2"

def download_k2(csv_path):
    df = pd.read_csv(csv_path)

    required_cols = ["hostname", "pl_name", "disposition", "pl_orbper", "pl_tranmid", "pl_trandur"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Falta la columna requerida: {col}")

    for idx, row in df.iterrows():
        hostname = str(row["hostname"]).strip()
        planet_name = str(row["pl_name"]).strip()
        
        # 1. Definir Subcarpeta
        raw_disposition = str(row["disposition"]).strip()
        disp_upper = raw_disposition.upper()

        if disp_upper == "CONFIRMED":
            sub_folder = "CONFIRMED"
        elif disp_upper == "CANDIDATE":
            sub_folder = "CANDIDATE"
        elif "FALSE POSITIVE" in disp_upper:
            sub_folder = "FALSE_POSITIVE"
        else:
            sub_folder = disp_upper.replace(" ", "_")

        # 2. Parámetros del planeta
        period = float(row["pl_orbper"])
        t0 = float(row["pl_tranmid"])
        duration = float(row["pl_trandur"])

        print(f"\n[{sub_folder}] Procesando K2 → {hostname} | {planet_name}")

        try:
            # Búsqueda inicial
            search = lk.search_lightcurve(hostname, mission="K2", author="K2")
            
            # Fallback si no encuentra author="K2"
            if len(search) == 0:
                search = lk.search_lightcurve(hostname, mission="K2")

            if len(search) == 0:
                print("  ⚠ No se encontró curva de luz.")
                continue

            # -----------------------------------------------------------
            # SELECCIÓN DE MEJOR CAMPAÑA
            # -----------------------------------------------------------
            target_lc = None
            
            # Si hay más de uno, elegimos el de mayor duración
            if len(search) > 1:
                try:
                    cols = search.table.colnames
                    if 't_max' in cols and 't_min' in cols:
                        durations = search.table["t_max"] - search.table["t_min"]
                        best_idx = np.argmax(durations)
                        print(f"  ℹ Seleccionando mejor duración (idx={best_idx})")
                        target_lc = search[best_idx].download()
                    elif 't_stop' in cols and 't_start' in cols:
                        durations = search.table["t_stop"] - search.table["t_start"]
                        best_idx = np.argmax(durations)
                        print(f"  ℹ Seleccionando mejor duración (t_start/stop) (idx={best_idx})")
                        target_lc = search[best_idx].download()
                    else:
                        print("  ⚠ No se pudo determinar duración, usando el primero.")
                        target_lc = search[0].download()
                except Exception as e_sel:
                    print(f"  ⚠ Error selección (usando primero): {e_sel}")
                    target_lc = search[0].download()
            else:
                target_lc = search.download()

            if target_lc is None:
                print("  ⚠ Descarga fallida (None).")
                continue

            # Limpieza básica
            lc = target_lc.remove_nans().normalize()

            if len(lc) == 0:
                print("  ⚠ Curva vacía tras limpieza.")
                continue

            # -----------------------------------------------------------
            # CORRECCIÓN DEL ERROR MaskedNDArray
            # -----------------------------------------------------------
            # Forzamos la conversión a array de numpy puro usando np.array()
            # Esto elimina la "máscara" de Astropy que causa el fallo en np.save
            try:
                time_vals = lc.time.value
                flux_vals = lc.flux.value
            except AttributeError:
                # Fallback por si la versión de lightkurve es muy vieja/nueva
                time_vals = lc.time
                flux_vals = lc.flux

            # Aquí está la solución clave: np.ascontiguousarray o np.array fuerza el tipo
            time = np.array(time_vals, dtype=np.float32)
            flux = np.array(flux_vals, dtype=np.float32)

            # -----------------------------------------------------------
            # Guardado
            # -----------------------------------------------------------
            star_dir = os.path.join(OUTPUT_DIR, sub_folder, hostname.replace(" ", "_"))
            os.makedirs(star_dir, exist_ok=True)

            base_name = planet_name.replace(" ", "_")

            np.save(os.path.join(star_dir, f"{base_name}_time.npy"), time)
            np.save(os.path.join(star_dir, f"{base_name}_flux.npy"), flux)

            meta = {
                "hostname": hostname,
                "planet_name": planet_name,
                "disposition": raw_disposition,
                "period_days": period,
                "t0_bkjd": t0,
                "duration_hours": duration,
                "mission": "K2",
                "folder_category": sub_folder
            }

            pd.DataFrame([meta]).to_csv(os.path.join(star_dir, f"{base_name}_meta.csv"), index=False)
            print(f"  ✅ Guardado correctamente.")

        except Exception as e:
            # Imprimimos el error completo para debug si vuelve a pasar algo raro
            print(f"  ❌ Error crítico en {hostname}: {e}")

# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()
    download_k2(args.csv)