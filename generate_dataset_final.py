import os
import numpy as np
from scipy.interpolate import interp1d
from tqdm import tqdm  # pip install tqdm

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================
DIRS = {
    "K2": "K2",         # Carpeta con .npy
    "TESS": "TESS",     # Carpeta con .npz
    "Kepler": "Kepler"  # Carpeta con .npz
}

# 1 = Planeta Confirmado, 0 = Falso Positivo / No Planeta
LABEL_MAP = {
    "CONFIRMED": 1,
    "FALSE_POSITIVE": 0,
    # "CANDIDATE": 0  # Descomenta si quieres incluir candidatos como clase 0 (o crea clase 2)
}

# Tamaño de entrada para la IA (Crucial para CNNs)
INPUT_LEN = 2000 

# ==========================================
# 2. MOTOR DE PROCESAMIENTO
# ==========================================
def process_lightcurve(time, flux):
    """
    Toma una curva cruda, la limpia, la estandariza y la redimensiona.
    """
    # A. Limpieza básica
    mask = np.isfinite(flux) & np.isfinite(time)
    t = time[mask]
    f = flux[mask]
    
    if len(f) < 50: return None # Descartar curvas con muy pocos datos

    # B. Estandarización (Standard Scaler)
    # Transforma la media a 0 y la desviación estándar a 1.
    # Esto convierte tu 1.0 (astro) en 0.0 (IA).
    f_std = (f - np.mean(f)) / (np.std(f) + 1e-6)

    # C. Interpolación (Redimensionar a INPUT_LEN)
    x_new = np.linspace(t.min(), t.max(), INPUT_LEN)
    f_new = interp1d(t, f_std, kind='linear', fill_value="extrapolate")(x_new)
    
    return f_new.astype(np.float32)

def create_dataset():
    X_list = []
    Y_list = []
    
    print(f"🔨 Construyendo Dataset (Target Size: {INPUT_LEN})...")

    for mission, base_path in DIRS.items():
        if not os.path.exists(base_path):
            print(f"⚠ Saltando {mission} (Carpeta no encontrada)")
            continue
            
        print(f"\n>>> Procesando Misión: {mission}")

        for label_name, label_val in LABEL_MAP.items():
            folder_path = os.path.join(base_path, label_name)
            if not os.path.exists(folder_path): continue

            # Buscar archivos recursivamente
            files = []
            for r, d, f in os.walk(folder_path):
                for file in f:
                    if mission == "K2" and file.endswith("_flux.npy"):
                        files.append(os.path.join(r, file))
                    elif mission in ["TESS", "Kepler"] and file.endswith(".npz"):
                        files.append(os.path.join(r, file))

            print(f"   Categoría {label_name}: {len(files)} archivos.")

            # Barra de progreso
            for filepath in tqdm(files, leave=False):
                try:
                    time, flux = None, None

                    # --- CARGA K2 ---
                    if mission == "K2":
                        flux = np.load(filepath)
                        t_path = filepath.replace("_flux.npy", "_time.npy")
                        if os.path.exists(t_path):
                            time = np.load(t_path)
                    
                    # --- CARGA TESS / KEPLER ---
                    else:
                        with np.load(filepath) as data:
                            # Ya confirmamos que tus llaves son 'flux' y 'time'
                            if 'flux' in data and 'time' in data:
                                flux = data['flux']
                                time = data['time']
                            # Un fallback por seguridad
                            elif 'f' in data.files: 
                                flux = data['f']
                                time = data['t']

                    # --- PROCESAR Y GUARDAR ---
                    if flux is not None and time is not None:
                        processed_curve = process_lightcurve(time, flux)
                        
                        if processed_curve is not None:
                            X_list.append(processed_curve)
                            Y_list.append(label_val)

                except Exception:
                    continue # Si un archivo está corrupto, lo ignoramos

    # Conversión final a Numpy
    X = np.array(X_list)
    Y = np.array(Y_list)

    # Damos formato (N, 2000, 1) para que sea compatible con Conv1D
    X = np.expand_dims(X, axis=2)

    return X, Y

# ==========================================
# 3. EJECUCIÓN
# ==========================================
if __name__ == "__main__":
    X, Y = create_dataset()

    if len(X) > 0:
        print("\n" + "="*40)
        print("✅ DATASET COMPLETADO")
        print("="*40)
        print(f"Dimensiones X (Entrada): {X.shape}") # Ej: (5000, 2000, 1)
        print(f"Dimensiones Y (Salida):  {Y.shape}") # Ej: (5000,)
        
        # Guardar comprimido
        output_name = "exoplanet_dataset.npz"
        np.savez_compressed(output_name, X=X, Y=Y)
        print(f"\n💾 Guardado exitosamente en: {output_name}")
        print("Este es el archivo que usarás para entrenar tu modelo.")
    else:
        print("\n❌ Error: No se procesó ningún dato. Revisa tus rutas.")