"""
ANALISIS DE MOVIMIENTO Y ROTACION
Tracker de video con analisis cinematico

Bibliotecas: cv2, matplotlib, numpy
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
import sys
import os

# ============================================
# CONFIGURACION
# ============================================
VIDEO_PATH = "./Video_PS2.mp4"
OUTPUT_CSV = "tracking_results.csv"
FPS = 30  # Ajustar segun el video

# ============================================
# TRACKING DE VIDEO
# ============================================

def track_points(video_path):
    """Interfaz para tracking de dos puntos"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: No se pudo abrir '{video_path}'")
        return None, None, None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracked_p1 = []  # Punto 1: trayectoria
    tracked_p2 = []  # Punto 2: rotacion
    
    current_frame = 0
    selected_point = 1
    clicked_point = None
    
    window_name = "Tracker - Selecciona Puntos"
    cv2.namedWindow(window_name)
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal clicked_point
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_point = (x, y, selected_point)
    
    cv2.setMouseCallback(window_name, mouse_callback)
    
    print("\n" + "="*60)
    print("   TRACKING DE VIDEO - ANALISIS DE MOVIMIENTO")
    print("="*60)
    print("\nINSTRUCCIONES:")
    print("  [1] Seleccionar PUNTO 1 (trayectoria)")
    print("  [2] Seleccionar PUNTO 2 (rotacion)")
    print("  [Click] Marcar punto en frame actual")
    print("  [n] Siguiente frame")
    print("  [r] Frame anterior")
    print("  [q] Finalizar y generar analisis")
    print("="*60)
    
    while current_frame < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        ret, frame = cap.read()
        
        if not ret:
            break
        
        display = frame.copy()
        
        # Mostrar puntos ya marcados
        for pt in tracked_p1:
            if pt[0] == current_frame:
                cv2.circle(display, (pt[1], pt[2]), 8, (0, 255, 0), 2)
                cv2.putText(display, "P1", (pt[1]+12, pt[2]+5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                break
        
        for pt in tracked_p2:
            if pt[0] == current_frame:
                cv2.circle(display, (pt[1], pt[2]), 8, (0, 165, 255), 2)
                cv2.putText(display, "P2", (pt[1]+12, pt[2]+5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                break
        
        # Info en pantalla
        cv2.putText(display, f"Frame: {current_frame}/{total_frames-1}  |  Punto: P{selected_point}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, "[1]=P1 [2]=P2 [n]=sig [r]=atras [q]=fin", 
                   (10, display.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imshow(window_name, display)
        clicked_point = None
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if clicked_point is not None:
                x_coord, y_coord, point_num = clicked_point
                frame_num = current_frame
                
                if point_num == 1:
                    tracked_p1 = [pt for pt in tracked_p1 if pt[0] != frame_num]
                    tracked_p1.append((frame_num, x_coord, y_coord))
                    print(f"  Frame {frame_num}: P1 = ({x_coord}, {y_coord})")
                else:
                    tracked_p2 = [pt for pt in tracked_p2 if pt[0] != frame_num]
                    tracked_p2.append((frame_num, x_coord, y_coord))
                    print(f"  Frame {frame_num}: P2 = ({x_coord}, {y_coord})")
                break
            
            if key == ord('1'):
                selected_point = 1
                print("  >> Seleccionando PUNTO 1 (trayectoria)")
            
            if key == ord('2'):
                selected_point = 2
                print("  >> Seleccionando PUNTO 2 (rotacion)")
            
            if key == ord('n'):
                current_frame += 1
                break
            
            if key == ord('r'):
                if current_frame > 0:
                    current_frame -= 1
                break
            
            if key == ord('q'):
                current_frame = total_frames
                break
    
    cap.release()
    cv2.destroyAllWindows()
    
    tracked_p1.sort(key=lambda x: x[0])
    tracked_p2.sort(key=lambda x: x[0])
    
    return tracked_p1, tracked_p2, total_frames


# ============================================
# ANALISIS MATEMATICO
# ============================================

def polyfit_numpy(x, y, degree):
    """Ajuste polinomial usando numpy (sin scipy)"""
    # Usar polyfit de numpy
    coeffs = np.polyfit(x, y, degree)
    return np.poly1d(coeffs)


def numerical_derivative(y, t):
    """Derivada numerica con filtrado suave"""
    n = len(y)
    dy = np.zeros(n)
    
    for i in range(1, n-1):
        dy[i] = (y[i+1] - y[i-1]) / (2 * (t[i] - t[i-1]))
    
    # Extremos
    if n > 1:
        dy[0] = (y[1] - y[0]) / (t[1] - t[0])
        dy[-1] = (y[-1] - y[-2]) / (t[-1] - t[-2])
    
    return dy


def analyze_trajectory(tracked_points, origin_x, origin_y, fps=30):
    """Analizar trayectoria del punto 1"""
    
    if len(tracked_points) < 2:
        return None
    
    frames = np.array([pt[0] for pt in tracked_points])
    x_raw = np.array([pt[1] for pt in tracked_points])
    y_raw = np.array([pt[2] for pt in tracked_points])
    
    # Sistema de coordenadas: origen en primer frame
    x = x_raw - origin_x
    y = -(y_raw - origin_y)  # Invertir Y
    
    t = frames / fps
    
    # Posicion
    r = np.sqrt(x**2 + y**2)
    
    # Velocidad (derivada numerica)
    vx = numerical_derivative(x, t)
    vy = numerical_derivative(y, t)
    v = np.sqrt(vx**2 + vy**2)
    
    # Aceleracion
    ax = numerical_derivative(vx, t)
    ay = numerical_derivative(vy, t)
    a = np.sqrt(ax**2 + ay**2)
    
    # Fitting polinomial
    degree = min(4, len(frames) - 1)
    degree = max(1, degree)  # Al menos grado 1
    
    try:
        poly_x = polyfit_numpy(t, x, degree)
        poly_y = polyfit_numpy(t, y, degree)
        
        print(f"\n  Polinomio x(t) (grado {degree}):")
        print(f"  x(t) = {poly_x}")
        
        print(f"\n  Polinomio y(t) (grado {degree}):")
        print(f"  y(t) = {poly_y}")
        
    except Exception as e:
        print(f"  Error en ajuste: {e}")
        poly_x = np.poly1d([0])
        poly_y = np.poly1d([0])
    
    # Gravedad estimada (de ay)
    g_estimate = np.mean(np.abs(ay))
    
    return {
        't': t, 'frames': frames,
        'x': x, 'y': y, 'r': r,
        'vx': vx, 'vy': vy, 'v': v,
        'ax': ax, 'ay': ay, 'a': a,
        'poly_x': poly_x, 'poly_y': poly_y,
        'fps': fps, 'g': g_estimate,
        'origin_x': origin_x, 'origin_y': origin_y
    }


def analyze_rotation(p1_points, p2_points, fps=30):
    """Analizar rotacion del punto 2 alrededor del punto 1"""
    
    if not p1_points or not p2_points:
        return None
    
    all_frames = sorted(set([pt[0] for pt in p1_points] + [pt[0] for pt in p2_points]))
    
    theta = []
    valid_frames = []
    
    for frame in all_frames:
        p1 = None
        for pt in p1_points:
            if pt[0] == frame:
                p1 = (pt[1], pt[2])
                break
        
        p2 = None
        for pt in p2_points:
            if pt[0] == frame:
                p2 = (pt[1], pt[2])
                break
        
        if p1 and p2:
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            angle = np.arctan2(-dy, dx)
            theta.append(angle)
            valid_frames.append(frame)
    
    if len(theta) < 2:
        return None
    
    theta = np.array(theta)
    t = np.array(valid_frames) / fps
    
    # Desenvolver angulo
    theta_unwrapped = np.unwrap(theta)
    
    # Posicion angular
    theta_deg = np.degrees(theta_unwrapped)
    
    # Velocidad angular
    omega = numerical_derivative(theta_unwrapped, t)
    
    # Aceleracion angular
    alpha = numerical_derivative(omega, t)
    
    total_rotations = theta_unwrapped[-1] / (2 * np.pi)
    
    return {
        't': t, 'frames': valid_frames,
        'theta_rad': theta_unwrapped, 'theta_deg': theta_deg,
        'omega': omega, 'alpha': alpha,
        'total_rotations': total_rotations
    }


# ============================================
# GRAFICOS
# ============================================

def plot_position(data, save_path="position.png"):
    """Grafico de posicion"""
    if data is None:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('POSICION DEL PUNTO 1', fontsize=14, fontweight='bold')
    
    t = data['t']
    
    # X vs tiempo
    axes[0].plot(t, data['x'], 'b-o', markersize=4, linewidth=2)
    if data['poly_x']:
        t_smooth = np.linspace(t.min(), t.max(), 100)
        axes[0].plot(t_smooth, data['poly_x'](t_smooth), 'r--', linewidth=2, label='Ajuste polinomial')
    axes[0].set_xlabel('Tiempo (s)')
    axes[0].set_ylabel('x (pixeles)')
    axes[0].set_title('Posicion X')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Y vs tiempo
    axes[1].plot(t, data['y'], 'g-o', markersize=4, linewidth=2)
    if data['poly_y']:
        axes[1].plot(t_smooth, data['poly_y'](t_smooth), 'r--', linewidth=2, label='Ajuste polinomial')
    axes[1].set_xlabel('Tiempo (s)')
    axes[1].set_ylabel('y (pixeles)')
    axes[1].set_title('Posicion Y')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Trayectoria XY
    axes[2].plot(data['x'], data['y'], 'm-o', markersize=4, linewidth=1.5)
    axes[2].plot(data['x'][0], data['y'][0], 'go', markersize=12, label='Inicio')
    axes[2].plot(data['x'][-1], data['y'][-1], 'r*', markersize=15, label='Fin')
    axes[2].set_xlabel('x (pixeles)')
    axes[2].set_ylabel('y (pixeles)')
    axes[2].set_title('Trayectoria XY')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  >> Guardado: {save_path}")


def plot_velocity(data, save_path="velocity.png"):
    """Grafico de velocidad"""
    if data is None:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('VELOCIDAD DEL PUNTO 1', fontsize=14, fontweight='bold')
    
    t = data['t']
    
    axes[0].plot(t, data['vx'], 'b-', linewidth=2)
    axes[0].set_xlabel('Tiempo (s)')
    axes[0].set_ylabel('vx (pixeles/s)')
    axes[0].set_title('Velocidad X')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    axes[1].plot(t, data['vy'], 'g-', linewidth=2)
    axes[1].set_xlabel('Tiempo (s)')
    axes[1].set_ylabel('vy (pixeles/s)')
    axes[1].set_title('Velocidad Y')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    axes[2].plot(t, data['v'], 'm-', linewidth=2.5)
    axes[2].set_xlabel('Tiempo (s)')
    axes[2].set_ylabel('|v| (pixeles/s)')
    axes[2].set_title('Rapidez')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  >> Guardado: {save_path}")


def plot_acceleration(data, save_path="acceleration.png"):
    """Grafico de aceleracion"""
    if data is None:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('ACELERACION DEL PUNTO 1', fontsize=14, fontweight='bold')
    
    t = data['t']
    
    axes[0].plot(t, data['ax'], 'b-', linewidth=2)
    axes[0].set_xlabel('Tiempo (s)')
    axes[0].set_ylabel('ax (pixeles/s²)')
    axes[0].set_title('Aceleracion X')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(t, data['ay'], 'g-', linewidth=2)
    axes[1].set_xlabel('Tiempo (s)')
    axes[1].set_ylabel('ay (pixeles/s²)')
    axes[1].set_title('Aceleracion Y')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=-data['g'], color='r', linestyle='--', alpha=0.7, 
                    label=f'g = {data["g"]:.2f}')
    axes[1].legend()
    
    axes[2].plot(t, data['a'], 'm-', linewidth=2.5)
    axes[2].set_xlabel('Tiempo (s)')
    axes[2].set_ylabel('|a| (pixeles/s²)')
    axes[2].set_title('Aceleracion Magnitud')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  >> Guardado: {save_path}")


def plot_rotation(rot_data, save_path="rotation.png"):
    """Grafico de rotacion"""
    if rot_data is None:
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('ROTACION DEL PUNTO 2', fontsize=14, fontweight='bold')
    
    t = rot_data['t']
    
    # Posicion angular
    axes[0].plot(t, rot_data['theta_deg'], 'b-o', markersize=4, linewidth=2)
    axes[0].set_xlabel('Tiempo (s)')
    axes[0].set_ylabel('θ (grados)')
    axes[0].set_title('Posicion Angular')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Velocidad angular
    axes[1].plot(t, np.degrees(rot_data['omega']), 'g-', linewidth=2)
    axes[1].set_xlabel('Tiempo (s)')
    axes[1].set_ylabel('ω (°/s)')
    axes[1].set_title('Velocidad Angular')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Aceleracion angular
    axes[2].plot(t, np.degrees(rot_data['alpha']), 'r-', linewidth=2)
    axes[2].set_xlabel('Tiempo (s)')
    axes[2].set_ylabel('α (°/s²)')
    axes[2].set_title('Aceleracion Angular')
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  >> Guardado: {save_path}")


# ============================================
# GUARDAR DATOS
# ============================================

def save_results(tracked_p1, tracked_p2, traj_data, rot_data):
    """Guardar todos los resultados en CSV"""
    
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        
        writer.writerow(['='*60])
        writer.writerow(['RESULTADOS DE TRACKING'])
        writer.writerow(['='*60])
        writer.writerow([])
        
        # Punto 1
        writer.writerow(['PUNTO 1 - TRAYECTORIA'])
        writer.writerow(['Frame', 'x', 'y', 'r', 'vx', 'vy', 'v', 'ax', 'ay', 'a'])
        
        for i in range(len(traj_data['frames'])):
            writer.writerow([
                traj_data['frames'][i],
                f"{traj_data['x'][i]:.2f}",
                f"{traj_data['y'][i]:.2f}",
                f"{traj_data['r'][i]:.2f}",
                f"{traj_data['vx'][i]:.2f}",
                f"{traj_data['vy'][i]:.2f}",
                f"{traj_data['v'][i]:.2f}",
                f"{traj_data['ax'][i]:.2f}",
                f"{traj_data['ay'][i]:.2f}",
                f"{traj_data['a'][i]:.2f}"
            ])
        
        writer.writerow([])
        writer.writerow(['='*60])
        writer.writerow([])
        
        # Punto 2
        if rot_data:
            writer.writerow(['PUNTO 2 - ROTACION'])
            writer.writerow(['Frame', 'Theta(rad)', 'Theta(deg)', 'Omega(rad/s)', 'Alpha(rad/s^2)'])
            
            for i in range(len(rot_data['frames'])):
                writer.writerow([
                    rot_data['frames'][i],
                    f"{rot_data['theta_rad'][i]:.4f}",
                    f"{rot_data['theta_deg'][i]:.2f}",
                    f"{rot_data['omega'][i]:.4f}",
                    f"{rot_data['alpha'][i]:.4f}"
                ])
        
        writer.writerow([])
        writer.writerow(['='*60])
        writer.writerow([])
        
        # Resumen
        writer.writerow(['RESUMEN'])
        writer.writerow(['Metrica', 'Valor'])
        writer.writerow(['Frames P1', len(traj_data['frames'])])
        writer.writerow(['Frames P2', len(rot_data['frames']) if rot_data else 0])
        writer.writerow(['V_max', f"{np.max(traj_data['v']):.2f} pix/s"])
        writer.writerow(['V_min', f"{np.min(traj_data['v']):.2f} pix/s"])
        writer.writerow(['V_prom', f"{np.mean(traj_data['v']):.2f} pix/s"])
        writer.writerow(['A_prom', f"{np.mean(traj_data['a']):.2f} pix/s^2"])
        writer.writerow(['Gravedad', f"{traj_data['g']:.2f} pix/s^2"])
        
        if rot_data:
            writer.writerow(['Rotaciones', f"{rot_data['total_rotations']:.2f}"])
            writer.writerow(['Omega_max', f"{np.max(np.abs(rot_data['omega'])):.4f} rad/s"])
    
    print(f"\n  >> Datos guardados: {OUTPUT_CSV}")


def print_summary(traj_data, rot_data):
    """Imprimir resumen"""
    
    print("\n" + "="*60)
    print("   RESUMEN DE RESULTADOS")
    print("="*60)
    
    print("\n>>> PUNTO 1 (Trayectoria)")
    print(f"    Frames: {len(traj_data['frames'])}")
    print(f"    V_max: {np.max(traj_data['v']):.2f} pix/s")
    print(f"    V_min: {np.min(traj_data['v']):.2f} pix/s")
    print(f"    V_prom: {np.mean(traj_data['v']):.2f} pix/s")
    print(f"    A_prom: {np.mean(traj_data['a']):.2f} pix/s²")
    print(f"    Gravedad estimada: {traj_data['g']:.2f} pix/s²")
    
    if traj_data['poly_x'] and traj_data['poly_y']:
        print(f"\n    Polinomios:")
        print(f"    x(t) = {traj_data['poly_x']}")
        print(f"    y(t) = {traj_data['poly_y']}")
    
    if rot_data:
        print("\n>>> PUNTO 2 (Rotacion)")
        print(f"    Frames: {len(rot_data['frames'])}")
        print(f"    Rotaciones: {rot_data['total_rotations']:.2f}")
        print(f"    Omega_max: {np.max(np.abs(rot_data['omega'])):.4f} rad/s")
        print(f"    Omega_prom: {np.mean(np.abs(rot_data['omega'])):.4f} rad/s")
        print(f"    Alpha_max: {np.max(np.abs(rot_data['alpha'])):.4f} rad/s²")
    
    print("="*60)


# ============================================
# MAIN
# ============================================

def main():
    print("\n" + "="*60)
    print("   ANALISIS DE MOVIMIENTO - TRACKING DE VIDEO")
    print("="*60)
    
    # Verificar video
    if not os.path.exists(VIDEO_PATH):
        print(f"\nError: No se encontro '{VIDEO_PATH}'")
        print("Coloca el archivo de video en la carpeta actual.")
        return
    
    # Tracking
    print("\nPASO 1: Tracking de puntos\n")
    tracked_p1, tracked_p2, total_frames = track_points(VIDEO_PATH)
    
    if not tracked_p1:
        print("Error: No se capturo el Punto 1")
        return
    
    print(f"\nPuntos capturados - P1: {len(tracked_p1)}, P2: {len(tracked_p2)}")
    
    # Origen
    print("\nPASO 2: Sistema de coordenadas")
    first_frame = min([pt[0] for pt in tracked_p1])
    for pt in tracked_p1:
        if pt[0] == first_frame:
            origin_x, origin_y = pt[1], pt[2]
            break
    print(f"    Origen (0,0) en frame {first_frame}: ({origin_x}, {origin_y})")
    
    # Analisis
    print("\nPASO 3: Analisis cinematico")
    traj_data = analyze_trajectory(tracked_p1, origin_x, origin_y, fps=FPS)
    rot_data = analyze_rotation(tracked_p1, tracked_p2, fps=FPS)
    
    # Graficos
    print("\nPASO 4: Generando graficos")
    plot_position(traj_data, "1_position.png")
    plot_velocity(traj_data, "2_velocity.png")
    plot_acceleration(traj_data, "3_acceleration.png")
    plot_rotation(rot_data, "4_rotation.png")
    
    # Guardar
    print("\nPASO 5: Guardando resultados")
    save_results(tracked_p1, tracked_p2, traj_data, rot_data)
    print_summary(traj_data, rot_data)
    
    print("\n" + "="*60)
    print("   ANALISIS COMPLETO")
    print("="*60)
    print("\nArchivos generados:")
    print("  1_position.png     - Posicion (x, y, trayectoria)")
    print("  2_velocity.png     - Velocidad (vx, vy, |v|)")
    print("  3_acceleration.png - Aceleracion (ax, ay, |a|)")
    print("  4_rotation.png     - Rotacion (theta, omega, alpha)")
    print(f"  {OUTPUT_CSV}   - Datos completos")
    print("\n")


if __name__ == "__main__":
    main()