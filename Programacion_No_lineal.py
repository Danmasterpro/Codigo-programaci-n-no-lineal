import numpy as np
import matplotlib.pyplot as plt

# ============================
# Función objetivo
# ============================
def f(x):
    return (x[0]-2)**2 + (x[1]-3)**2

# ============================
# Gradiente
# ============================
def gradiente(x):
    return np.array([
        2*(x[0]-2),
        2*(x[1]-3)
    ])

# ============================
# Hessiano
# ============================
def hessiano():
    return np.array([[2, 0],
                     [0, 2]])

# ============================
# Descenso por gradiente
# ============================
x_actual = np.array([0.5, 0.5])
alpha = 0.2
tolerancia = 0.001
max_iter = 100

trayectoria = [x_actual.copy()]

for i in range(max_iter):
    grad = gradiente(x_actual)
    x_nuevo = x_actual - alpha * grad
    error = np.linalg.norm(x_nuevo - x_actual)

    trayectoria.append(x_nuevo.copy())

    if error < tolerancia:
        break

    x_actual = x_nuevo

trayectoria = np.array(trayectoria)

# ============================
# Clasificación del punto
# ============================
autovalores = np.linalg.eigvals(hessiano())

if np.all(autovalores > 0):
    print("El punto es un MÍNIMO local estable")

# ============================
# Puntos a etiquetar
# ============================
centro = np.array([2, 3])
inicio = trayectoria[0]

puntos_intermedios = [
    inicio + (centro - inicio) * 1/4,
    inicio + (centro - inicio) * 2/4,
    inicio + (centro - inicio) * 3/4
]

puntos_etiqueta = [centro] + puntos_intermedios

# ============================
# GRAFICAR
# ============================

x = np.linspace(0, 6, 100)
y = np.linspace(0, 6, 100)
X, Y = np.meshgrid(x, y)
Z = (X-2)**2 + (Y-3)**2

fig = plt.figure(figsize=(12,5))

# ---------- 3D ----------
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(X, Y, Z, alpha=0.5)

ax1.plot(trayectoria[:,0],
         trayectoria[:,1],
         [f(p) for p in trayectoria],
         marker="o")

# Etiquetas
for p in puntos_etiqueta:
    ax1.text(p[0], p[1], f(p),
             f"({p[0]:.2f},{p[1]:.2f})", fontsize=9)

# 🔴 Punto óptimo en rojo
ax1.scatter(2, 3, f([2,3]),
            color="red", s=120, label="Punto óptimo")

ax1.set_title("Superficie 3D")
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("f(x,y)")
ax1.legend()

# ---------- 2D ----------
ax2 = fig.add_subplot(122)
contorno = ax2.contour(X, Y, Z, levels=20)
ax2.clabel(contorno)

ax2.plot(trayectoria[:,0], trayectoria[:,1], marker="o")

# Etiquetas
for p in puntos_etiqueta:
    ax2.text(p[0]+0.05, p[1]+0.05,
             f"({p[0]:.2f},{p[1]:.2f})", fontsize=9)

# 🔴 Punto óptimo en rojo
ax2.scatter(2, 3, color="red", s=120, label="Punto óptimo")

ax2.set_title("Plano cartesiano")
ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()
