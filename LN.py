"""
AGREGAR LINEA PERFECTA AUTOMATICA
Detecta automáticamente el tipo de función (línea, parábola, polinomio, etc.)
y agrega la línea perfecta correspondiente a cada gráfica

Uso: python add_perfect_lines.py
"""

import numpy as np
import matplotlib.pyplot as plt
import csv
from scipy.interpolate import UnivariateSpline
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURACION
# ============================================
CSV_FILE = "tracking_results.csv"
FPS = 30

# ============================================
# LECTURA DE DATOS
# ============================================

def read_tracking_data(csv_file):
    """Leer datos del CSV generado por el tracking"""
    
    traj_data = {
        'frames': [], 'x': [], 'y': [], 'r': [],
        'vx': [], 'vy': [], 'v': [],
        'ax': [], 'ay': [], 'a': []
    }
    
    rot_data = {
        'frames': [], 'theta_rad': [], 'theta_deg': [],
        'omega': [], 'alpha': []
    }
    
    section = None
    
    try:
        with open(csv_file, 'r') as f:
            reader = csv.reader(f)
            
            for row in reader:
                if not row:
                    continue
                
                # Detectar secciones
                if 'PUNTO 1' in row[0]:
                    section = 'traj'
                    continue
                elif 'PUNTO 2' in row[0]:
                    section = 'rot'
                    continue
                elif 'RESUMEN' in row[0]:
                    section = None
                    continue
                
                # Saltar encabezados
                if any(x in row[0] for x in ['Frame', 'Metrica', '=', 'RESULTADOS']):
                    continue
                
                # Leer datos de trayectoria
                if section == 'traj' and len(row) >= 10:
                    try:
                        traj_data['frames'].append(int(row[0]))
                        traj_data['x'].append(float(row[1]))
                        traj_data['y'].append(float(row[2]))
                        traj_data['r'].append(float(row[3]))
                        traj_data['vx'].append(float(row[4]))
                        traj_data['vy'].append(float(row[5]))
                        traj_data['v'].append(float(row[6]))
                        traj_data['ax'].append(float(row[7]))
                        traj_data['ay'].append(float(row[8]))
                        traj_data['a'].append(float(row[9]))
                    except (ValueError, IndexError):
                        pass
                
                # Leer datos de rotacion
                elif section == 'rot' and len(row) >= 5:
                    try:
                        rot_data['frames'].append(int(row[0]))
                        rot_data['theta_rad'].append(float(row[1]))
                        rot_data['theta_deg'].append(float(row[2]))
                        rot_data['omega'].append(float(row[3]))
                        rot_data['alpha'].append(float(row[4]))
                    except (ValueError, IndexError):
                        pass
    
    except FileNotFoundError:
        print(f"Error: No se encontro '{csv_file}'")
        return None, None
    
    # Convertir a numpy arrays
    for key in traj_data:
        traj_data[key] = np.array(traj_data[key])
    
    for key in rot_data:
        rot_data[key] = np.array(rot_data[key])
    
    if len(traj_data['frames']) == 0:
        print("Error: No se encontraron datos de trayectoria")
        return None, None
    
    return traj_data, rot_data if len(rot_data['frames']) > 0 else None


# ============================================
# DETECCION AUTOMATICA DE TIPO DE FUNCION
# ============================================

def calculate_r_squared(y_true, y_pred):
    """Calcular R² (coeficiente de determinación)"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0
    return 1 - (ss_res / ss_tot)


def test_linear(t, y):
    """Probar ajuste lineal: y = at + b"""
    try:
        coeffs = np.polyfit(t, y, 1)
        poly = np.poly1d(coeffs)
        y_pred = poly(t)
        r2 = calculate_r_squared(y, y_pred)
        return poly, y_pred, r2, "Lineal"
    except:
        return None, None, -1, "Lineal"


def test_quadratic(t, y):
    """Probar ajuste cuadrático: y = at² + bt + c"""
    try:
        coeffs = np.polyfit(t, y, 2)
        poly = np.poly1d(coeffs)
        y_pred = poly(t)
        r2 = calculate_r_squared(y, y_pred)
        return poly, y_pred, r2, "Parábola"
    except:
        return None, None, -1, "Parábola"


def test_cubic(t, y):
    """Probar ajuste cúbico: y = at³ + bt² + ct + d"""
    try:
        coeffs = np.polyfit(t, y, 3)
        poly = np.poly1d(coeffs)
        y_pred = poly(t)
        r2 = calculate_r_squared(y, y_pred)
        return poly, y_pred, r2, "Cúbica"
    except:
        return None, None, -1, "Cúbica"


def test_quartic(t, y):
    """Probar ajuste de grado 4: y = at⁴ + bt³ + ct² + dt + e"""
    try:
        coeffs = np.polyfit(t, y, 4)
        poly = np.poly1d(coeffs)
        y_pred = poly(t)
        r2 = calculate_r_squared(y, y_pred)
        return poly, y_pred, r2, "Grado 4"
    except:
        return None, None, -1, "Grado 4"


def test_spline(t, y):
    """Probar ajuste con spline suavizada"""
    try:
        if len(t) < 4:
            return None, None, -1, "Spline"
        
        # Estimar factor de suavizado
        dy = np.diff(y)
        noise = np.std(dy) if len(dy) > 0 else 1
        s = len(t) * noise ** 2 * 10
        
        spl = UnivariateSpline(t, y, s=s, k=min(3, len(t)-1))
        y_pred = spl(t)
        r2 = calculate_r_squared(y, y_pred)
        return spl, y_pred, r2, "Spline"
    except:
        return None, None, -1, "Spline"


def detect_best_fit(t, y, name=""):
    """
    Detectar automáticamente el mejor ajuste
    
    Returns:
        (función, y_predicho, R², tipo, descripción)
    """
    
    results = []
    
    # Probar diferentes tipos de ajuste
    poly_lin, y_lin, r2_lin, type_lin = test_linear(t, y)
    if r2_lin >= 0:
        results.append((poly_lin, y_lin, r2_lin, type_lin, "Línea recta"))
    
    poly_quad, y_quad, r2_quad, type_quad = test_quadratic(t, y)
    if r2_quad >= 0:
        results.append((poly_quad, y_quad, r2_quad, type_quad, "Parábola"))
    
    poly_cub, y_cub, r2_cub, type_cub = test_cubic(t, y)
    if r2_cub >= 0:
        results.append((poly_cub, y_cub, r2_cub, type_cub, "Polinomio cúbico"))
    
    poly_quart, y_quart, r2_quart, type_quart = test_quartic(t, y)
    if r2_quart >= 0:
        results.append((poly_quart, y_quart, r2_quart, type_quart, "Polinomio grado 4"))
    
    spl, y_spl, r2_spl, type_spl = test_spline(t, y)
    if r2_spl >= 0:
        results.append((spl, y_spl, r2_spl, type_spl, "Spline suavizada"))
    
    # Seleccionar el mejor (mayor R²)
    if not results:
        return None, y, 0, "Ninguno", "Sin ajuste"
    
    best = max(results, key=lambda x: x[2])
    
    print(f"    {name}:")
    print(f"      ✓ Mejor ajuste: {best[3]} (R² = {best[2]:.6f})")
    
    return best[0], best[1], best[2], best[3], best[4]


# ============================================
# GRAFICOS CON LINEA PERFECTA
# ============================================

def plot_position_with_fit(traj_data, save_path="1_position.png"):
    """Posición con línea perfecta automática"""
    
    if traj_data is None or len(traj_data['frames']) == 0:
        return
    
    t = traj_data['frames'] / FPS
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('POSICION DEL PUNTO 1', fontsize=14, fontweight='bold')
    
    # ---- X ----
    ax = axes[0]
    ax.plot(t, traj_data['x'], 'b-o', markersize=4, linewidth=2, label='Datos')
    
    func_x, y_fit_x, r2_x, type_x, desc_x = detect_best_fit(t, traj_data['x'], "Posición X")
    ax.plot(t, y_fit_x, 'r-', linewidth=3, label=f'Ajuste: {desc_x}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('x (píxeles)', fontsize=11, fontweight='bold')
    ax.set_title('Posición X', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- Y ----
    ax = axes[1]
    ax.plot(t, traj_data['y'], 'g-o', markersize=4, linewidth=2, label='Datos')
    
    func_y, y_fit_y, r2_y, type_y, desc_y = detect_best_fit(t, traj_data['y'], "Posición Y")
    ax.plot(t, y_fit_y, 'r-', linewidth=3, label=f'Ajuste: {desc_y}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('y (píxeles)', fontsize=11, fontweight='bold')
    ax.set_title('Posición Y', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- Trayectoria XY ----
    ax = axes[2]
    ax.plot(traj_data['x'], traj_data['y'], 'm-o', markersize=4, linewidth=1.5, label='Datos')
    
    # Usar los ajustes ya calculados
    ax.plot(y_fit_x, y_fit_y, 'r-', linewidth=3, label='Trayectoria ajustada', zorder=5)
    
    ax.plot(traj_data['x'][0], traj_data['y'][0], 'go', markersize=12, label='Inicio', zorder=6)
    ax.plot(traj_data['x'][-1], traj_data['y'][-1], 'r*', markersize=15, label='Fin', zorder=6)
    
    ax.set_xlabel('x (píxeles)', fontsize=11, fontweight='bold')
    ax.set_ylabel('y (píxeles)', fontsize=11, fontweight='bold')
    ax.set_title('Trayectoria XY', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Guardado: {save_path}\n")


def plot_velocity_with_fit(traj_data, save_path="2_velocity.png"):
    """Velocidad con línea perfecta automática"""
    
    if traj_data is None or len(traj_data['frames']) == 0:
        return
    
    t = traj_data['frames'] / FPS
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('VELOCIDAD DEL PUNTO 1', fontsize=14, fontweight='bold')
    
    # ---- VX ----
    ax = axes[0]
    ax.plot(t, traj_data['vx'], 'b-', linewidth=2, label='Datos')
    
    func_vx, y_fit_vx, r2_vx, type_vx, desc_vx = detect_best_fit(t, traj_data['vx'], "Velocidad X")
    ax.plot(t, y_fit_vx, 'r-', linewidth=3, label=f'Ajuste: {desc_vx}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('vx (píxeles/s)', fontsize=11, fontweight='bold')
    ax.set_title('Velocidad X', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- VY ----
    ax = axes[1]
    ax.plot(t, traj_data['vy'], 'g-', linewidth=2, label='Datos')
    
    func_vy, y_fit_vy, r2_vy, type_vy, desc_vy = detect_best_fit(t, traj_data['vy'], "Velocidad Y")
    ax.plot(t, y_fit_vy, 'r-', linewidth=3, label=f'Ajuste: {desc_vy}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('vy (píxeles/s)', fontsize=11, fontweight='bold')
    ax.set_title('Velocidad Y', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- Rapidez ----
    ax = axes[2]
    ax.plot(t, traj_data['v'], 'm-', linewidth=2.5, label='Datos')
    
    func_v, y_fit_v, r2_v, type_v, desc_v = detect_best_fit(t, traj_data['v'], "Rapidez")
    ax.plot(t, y_fit_v, 'r-', linewidth=3, label=f'Ajuste: {desc_v}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('|v| (píxeles/s)', fontsize=11, fontweight='bold')
    ax.set_title('Rapidez', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Guardado: {save_path}\n")


def plot_acceleration_with_fit(traj_data, save_path="3_acceleration.png"):
    """Aceleración con línea perfecta automática"""
    
    if traj_data is None or len(traj_data['frames']) == 0:
        return
    
    t = traj_data['frames'] / FPS
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('ACELERACION DEL PUNTO 1', fontsize=14, fontweight='bold')
    
    # ---- AX ----
    ax = axes[0]
    ax.plot(t, traj_data['ax'], 'b-', linewidth=2, label='Datos')
    
    func_ax, y_fit_ax, r2_ax, type_ax, desc_ax = detect_best_fit(t, traj_data['ax'], "Aceleración X")
    ax.plot(t, y_fit_ax, 'r-', linewidth=3, label=f'Ajuste: {desc_ax}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('ax (píxeles/s²)', fontsize=11, fontweight='bold')
    ax.set_title('Aceleración X', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- AY ----
    ax = axes[1]
    ax.plot(t, traj_data['ay'], 'g-', linewidth=2, label='Datos')
    
    func_ay, y_fit_ay, r2_ay, type_ay, desc_ay = detect_best_fit(t, traj_data['ay'], "Aceleración Y")
    ax.plot(t, y_fit_ay, 'r-', linewidth=3, label=f'Ajuste: {desc_ay}', zorder=5)
    
    # Gravedad estimada
    g_estimate = np.mean(np.abs(traj_data['ay']))
    ax.axhline(y=-g_estimate, color='orange', linestyle='--', linewidth=2, 
               label=f'g = {g_estimate:.2f}', alpha=0.7)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('ay (píxeles/s²)', fontsize=11, fontweight='bold')
    ax.set_title('Aceleración Y', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- Magnitud ----
    ax = axes[2]
    ax.plot(t, traj_data['a'], 'm-', linewidth=2.5, label='Datos')
    
    func_a, y_fit_a, r2_a, type_a, desc_a = detect_best_fit(t, traj_data['a'], "Magnitud Aceleración")
    ax.plot(t, y_fit_a, 'r-', linewidth=3, label=f'Ajuste: {desc_a}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('|a| (píxeles/s²)', fontsize=11, fontweight='bold')
    ax.set_title('Aceleración Magnitud', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Guardado: {save_path}\n")


def plot_rotation_with_fit(rot_data, save_path="4_rotation.png"):
    """Rotación con línea perfecta automática"""
    
    if rot_data is None or len(rot_data['frames']) == 0:
        return
    
    t = rot_data['frames'] / FPS
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('ROTACION DEL PUNTO 2', fontsize=14, fontweight='bold')
    
    # ---- Posición Angular ----
    ax = axes[0]
    ax.plot(t, rot_data['theta_deg'], 'b-o', markersize=4, linewidth=2, label='Datos')
    
    func_theta, y_fit_theta, r2_theta, type_theta, desc_theta = detect_best_fit(t, rot_data['theta_deg'], "Posición Angular")
    ax.plot(t, y_fit_theta, 'r-', linewidth=3, label=f'Ajuste: {desc_theta}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('θ (grados)', fontsize=11, fontweight='bold')
    ax.set_title('Posición Angular', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- Velocidad Angular ----
    ax = axes[1]
    omega_deg = np.degrees(rot_data['omega'])
    ax.plot(t, omega_deg, 'g-', linewidth=2, label='Datos')
    
    func_omega, y_fit_omega, r2_omega, type_omega, desc_omega = detect_best_fit(t, omega_deg, "Velocidad Angular")
    ax.plot(t, y_fit_omega, 'r-', linewidth=3, label=f'Ajuste: {desc_omega}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('ω (°/s)', fontsize=11, fontweight='bold')
    ax.set_title('Velocidad Angular', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ---- Aceleración Angular ----
    ax = axes[2]
    alpha_deg = np.degrees(rot_data['alpha'])
    ax.plot(t, alpha_deg, 'r-', linewidth=2, label='Datos')
    
    func_alpha, y_fit_alpha, r2_alpha, type_alpha, desc_alpha = detect_best_fit(t, alpha_deg, "Aceleración Angular")
    ax.plot(t, y_fit_alpha, 'darkred', linewidth=3, label=f'Ajuste: {desc_alpha}', zorder=5)
    
    ax.set_xlabel('Tiempo (s)', fontsize=11, fontweight='bold')
    ax.set_ylabel('α (°/s²)', fontsize=11, fontweight='bold')
    ax.set_title('Aceleración Angular', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Guardado: {save_path}\n")


# ============================================
# MAIN
# ============================================

def main():
    print("\n" + "="*70)
    print("   AGREGAR LINEA PERFECTA AUTOMATICA")
    print("="*70)
    
    print(f"\nLeyendo datos de: {CSV_FILE}")
    traj_data, rot_data = read_tracking_data(CSV_FILE)
    
    if traj_data is None:
        print("Error: No se pudieron leer los datos")
        return
    
    print(f"✓ Datos de trayectoria: {len(traj_data['frames'])} frames")
    if rot_data is not None:
        print(f"✓ Datos de rotación: {len(rot_data['frames'])} frames")
    
    print("\n" + "="*70)
    print("   DETECTANDO TIPO DE FUNCION Y GENERANDO GRAFICOS")
    print("="*70 + "\n")
    
    print("Gráfica 1: POSICION")
    plot_position_with_fit(traj_data, "1_position.png")
    
    print("Gráfica 2: VELOCIDAD")
    plot_velocity_with_fit(traj_data, "2_velocity.png")
    
    print("Gráfica 3: ACELERACION")
    plot_acceleration_with_fit(traj_data, "3_acceleration.png")
    
    if rot_data is not None:
        print("Gráfica 4: ROTACION")
        plot_rotation_with_fit(rot_data, "4_rotation.png")
    
    print("="*70)
    print("   ✓ GRAFICOS COMPLETADOS CON LINEAS PERFECTAS")
    print("="*70)
    print("\nArchivos generados:")
    print("  1_position.png     - Posición con línea perfecta")
    print("  2_velocity.png     - Velocidad con línea perfecta")
    print("  3_acceleration.png - Aceleración con línea perfecta")
    print("  4_rotation.png     - Rotación con línea perfecta")
    print("\nCada gráfica muestra en ROJO la línea perfecta detectada automáticamente")
    print("(línea recta, parábola, polinomio, o spline según corresponda)\n")


if __name__ == "__main__":
    main()
