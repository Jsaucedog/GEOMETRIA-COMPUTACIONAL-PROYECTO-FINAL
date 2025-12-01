# SISTEMA_DE_CAMARAS_COMPLETO.py
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import math
import numpy as np
import heapq

# --- CONSTANTES GLOBALES ---
LIMITES_MAPA = (0, 0, 100, 100)
TAMANO_CELDA_DEFECTO = 2.5
RADIO_ROBOT_DEFECTO = 3.0
COSTO_DIAGONAL = math.sqrt(2)

DIRECCIONES_ASTAR = [
    (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
    (1, 1, COSTO_DIAGONAL), (-1, -1, COSTO_DIAGONAL), (1, -1, COSTO_DIAGONAL), (-1, 1, COSTO_DIAGONAL)
]

# ---------------------------
# Funciones geométricas
# ---------------------------
def distancia(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def interseccion_seg(a, b, c, d):
    x1,y1=a; x2,y2=b; x3,y3=c; x4,y4=d
    denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
    if abs(denom) < 1e-9: return None
    t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
    u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
    if 0 <= t <= 1 and 0 <= u <= 1:
        return (x1 + t*(x2-x1), y1 + t*(y2-y1))
    return None

def punto_en_poligono(pt, poly):
    x,y=pt; inside=False; n=len(poly)
    for i in range(n):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%n]
        # Ray casting
        if ((y1>y) != (y2>y)) and (x < (x2-x1)*(y-y1)/(y2-y1 + 1e-16) + x1):
            inside = not inside
    return inside

def poligono_visibilidad_desde_camara(camara, obstaculos, n_muestras=180):
    cx,cy = camara['x'], camara['y']
    orientacion = math.radians(camara.get('orientacion',0))
    fov = math.radians(camara.get('fov',90))
    rango = float(camara.get('rango',60.0))

    half = fov/2.0
    if fov >= 2*math.pi - 1e-6:
        angulos = np.linspace(0, 2*math.pi, n_muestras)
    else:
        angulos = np.linspace(orientacion-half, orientacion+half, max(36, int(n_muestras*(fov/(2*math.pi)))))

    pts=[]
    for ang in angulos:
        dx,dy=math.cos(ang), math.sin(ang)
        extremo_rayo = (cx + dx*rango, cy + dy*rango)
        closest=None; dmin=float('inf')

        for poly in obstaculos:
            for i in range(len(poly)):
                a,b=poly[i], poly[(i+1)%len(poly)]
                inter = interseccion_seg((cx,cy), extremo_rayo, a, b)
                if inter:
                    d = distancia((cx,cy), inter)
                    if d < dmin:
                        dmin=d; closest=inter
        pts.append(closest if closest else extremo_rayo)

    filtrado=[]
    for p in pts:
        if not filtrado or distancia(filtrado[-1], p) > 1e-6:
            filtrado.append(p)

    return filtrado

# ---------------------------
# Inflado y A*
# ---------------------------
def obstaculos_a_grilla(obstaculos, limites, tamano_celda):
    xmin,ymin,xmax,ymax = limites
    nx = int(math.ceil((xmax - xmin) / tamano_celda))
    ny = int(math.ceil((ymax - ymin) / tamano_celda))
    grilla = np.zeros((ny, nx), dtype=np.uint8)

    for i in range(ny):
        for j in range(nx):
            cx = xmin + (j+0.5)*tamano_celda
            cy = ymin + (i+0.5)*tamano_celda
            for poly in obstaculos:
                if punto_en_poligono((cx,cy), poly):
                    grilla[i,j]=1
                    break
    return grilla, (xmin,ymin,nx,ny)

def dilatar_grilla(grilla, radio_celdas):
    if radio_celdas <= 0: return grilla.copy()
    ny,nx = grilla.shape
    salida = grilla.copy()
    ys,xs = np.nonzero(grilla)

    for (i,j) in zip(ys,xs):
        imin = max(0, i-radio_celdas); imax = min(ny-1, i+radio_celdas)
        jmin = max(0, j-radio_celdas); jmax = min(nx-1, j+radio_celdas)
        salida[imin:imax+1, jmin:jmax+1] = 1

    return salida

def astar_grilla(grilla, inicio, meta):
    ny,nx = grilla.shape
    sx,sy = inicio; gx,gy = meta

    if not (0<=sx<nx and 0<=sy<ny and 0<=gx<nx and 0<=gy<ny): return None
    if grilla[sy,sx] == 1 or grilla[gy,gx] == 1: return None

    def h(a,b): return math.hypot(a[0]-b[0], a[1]-b[1])

    cola_abierta = []
    heapq.heappush(cola_abierta, (h(inicio,meta), 0, inicio))
    padre = {inicio:None}
    gscore = {inicio:0}
    visitados = set()

    while cola_abierta:
        f,g,actual = heapq.heappop(cola_abierta)
        if actual in visitados: continue
        visitados.add(actual)

        if actual == meta:
            camino=[]
            cur=actual
            while cur:
                camino.append(cur); cur=padre[cur]
            return camino[::-1]

        cx,cy = actual

        for dx, dy, costo in DIRECCIONES_ASTAR:
            nxp,nyp = cx+dx, cy+dy

            if 0<=nxp<nx and 0<=nyp<ny and grilla[nyp,nxp]==0:
                ng = g + costo
                vecino = (nxp,nyp)

                if ng < gscore.get(vecino, float('inf')):
                    gscore[vecino]=ng
                    padre[vecino]=actual
                    heapq.heappush(cola_abierta, (ng + h(vecino,meta), ng, vecino))
    return None

# ---------------------------
## QUICKHULL (cáscara convexa)
# ---------------------------
def obtener_lado_linea(p1, p2, p3):
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

def encontrar_punto_mas_lejano(p1, p2, conjunto_puntos):
    d_max = 0
    punto_max = None
    for p in conjunto_puntos:
        d = abs(obtener_lado_linea(p1, p2, p))
        if d > d_max:
            d_max = d
            punto_max = p
    return punto_max

def quickhull_recursivo(p1, p2, conjunto_puntos, hull):
    if not conjunto_puntos: return

    p_max = encontrar_punto_mas_lejano(p1, p2, conjunto_puntos)
    if p_max is None: return

    try:
        idx_p1 = hull.index(p1)
        hull.insert(idx_p1 + 1, p_max)
    except ValueError:
        return

    conjunto_1 = [p for p in conjunto_puntos if obtener_lado_linea(p1, p_max, p) > 0]
    conjunto_2 = [p for p in conjunto_puntos if obtener_lado_linea(p_max, p2, p) > 0]

    quickhull_recursivo(p1, p_max, conjunto_1, hull)
    quickhull_recursivo(p_max, p2, conjunto_2, hull)

def quickhull(puntos):
    if len(puntos) < 3: return puntos
    p_min_x = min(puntos, key=lambda p: p[0])
    p_max_x = max(puntos, key=lambda p: p[0])
    hull = [p_min_x, p_max_x]
    conjunto_arriba = []; conjunto_abajo = []
    for p in puntos:
        if p != p_min_x and p != p_max_x:
            lado = obtener_lado_linea(p_min_x, p_max_x, p)
            if lado > 0: conjunto_arriba.append(p)
            elif lado < 0: conjunto_abajo.append(p)
    quickhull_recursivo(p_min_x, p_max_x, conjunto_arriba, hull)
    quickhull_recursivo(p_max_x, p_min_x, conjunto_abajo, hull)
    return hull

# ---------------------------
# APP GUI
# ---------------------------
class GeoVisionApp:
    def __init__(self, raiz):
        self.raiz = raiz
        self.raiz.title("GeoVision Interactivo - Geometría Computacional")
        self.raiz.geometry("1100x700")

        # Datos del modelo
        self.obstaculos=[]; self.poligono_actual=[]
        self.camaras=[]; self.ruta_intruso=[]
        self.modo=None; self.mostrar_huecos=[]
        self.grilla=None; self.info_grilla=None; self.inflada=None; self.coordenadas_camino=[]
        self.tamano_celda = TAMANO_CELDA_DEFECTO
        self.radio_robot = RADIO_ROBOT_DEFECTO
        self.cascara_convexa = []

        # Interacción
        self.indice_cam_seleccionada = -1
        self.arrastrando = False
        self.desplazamiento_arrastre = (0,0)

        # Animación estado
        self._ruta_animando = False
        self._indice_ruta = 0
        self._marcador_ruta = None
        self._id_after_ruta = None
        self._linea_cam_detectora = None

        self._intruso_animando = False
        self._indice_intruso = 0
        self._marcador_intruso = None
        self._id_after_intruso = None
        self._intruso_detectado_cualquiera = False
        self._linea_intruso_detectora = None

        # Matplotlib figure
        self.fig, self.ax = plt.subplots(figsize=(6,6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.raiz)
        self.canvas.get_tk_widget().pack(side='right', fill='both', expand=True)

        # Eventos matplotlib
        self.canvas.mpl_connect('button_press_event', self.al_clic)
        self.canvas.mpl_connect('button_release_event', self.al_soltar)
        self.canvas.mpl_connect('motion_notify_event', self.al_mover)
        self.canvas.mpl_connect('scroll_event', self.al_rueda)

        # UI
        self._configurar_ui()
        self._dibujar_base()

    def _configurar_ui(self):
        # Panel lateral con scroll
        panel_lateral = tk.Frame(self.raiz)
        panel_lateral.pack(side="left", fill="y")

        canvas_menu = tk.Canvas(panel_lateral, width=300)
        scrollbar_menu = tk.Scrollbar(panel_lateral, orient="vertical", command=canvas_menu.yview)
        canvas_menu.configure(yscrollcommand=scrollbar_menu.set)

        scrollbar_menu.pack(side="right", fill="y")
        canvas_menu.pack(side="left", fill="both", expand=True)

        self.menu_frame = tk.Frame(canvas_menu)
        canvas_menu.create_window((0, 0), window=self.menu_frame, anchor="nw")

        def _update_scroll(event):
            canvas_menu.configure(scrollregion=canvas_menu.bbox("all"))
        self.menu_frame.bind("<Configure>", _update_scroll)

        # Controles (dentro de menu_frame)
        ttk.Label(self.menu_frame, text="🛠️ Controles GeoVision", font=("Arial",14,"bold")).pack(pady=6)

        frame_dibujo = ttk.Labelframe(self.menu_frame, text="🌎 Diseño de Escena", padding=8)
        frame_dibujo.pack(fill='x', pady=5, padx=6)
        ttk.Button(frame_dibujo, text="✏️ Dibujar obstáculo", command=self.fijar_modo_dibujar_obstaculo).pack(fill='x', pady=2)
        ttk.Button(frame_dibujo, text="✅ Finalizar obstáculo", command=self.finalizar_obstaculo).pack(fill='x', pady=2)
        ttk.Button(frame_dibujo, text="📷 Colocar cámara", command=self.fijar_modo_colocar_camara).pack(fill='x', pady=2)
        ttk.Button(frame_dibujo, text="👆 Seleccionar/Mover", command=self.habilitar_modo_seleccion).pack(fill='x', pady=2)

        frame_geo = ttk.Labelframe(self.menu_frame, text="🔲 Geometría Avanzada", padding=8)
        frame_geo.pack(fill='x', pady=5, padx=6)
        ttk.Button(frame_geo, text="⬒ QuickHull (Cámaras)", command=self.calcular_quickhull).pack(fill='x', pady=4)

        frame_edicion = ttk.Labelframe(self.menu_frame, text="⚙️ Editar Cámara Seleccionada", padding=8)
        frame_edicion.pack(fill='x', pady=5, padx=6)
        ttk.Label(frame_edicion, text="FOV (deg):").pack(pady=(0,0))
        self.var_fov = tk.DoubleVar(); self.slider_fov = ttk.Scale(frame_edicion, from_=10, to=360, orient='horizontal', variable=self.var_fov, command=self.al_cambiar_slider); self.slider_fov.pack(fill='x', pady=2)
        self.etiqueta_fov = ttk.Label(frame_edicion, text="FOV: -"); self.etiqueta_fov.pack()
        ttk.Label(frame_edicion, text="Rango:").pack(pady=(4,0))
        self.var_rango = tk.DoubleVar(); self.slider_rango = ttk.Scale(frame_edicion, from_=5, to=200, orient='horizontal', variable=self.var_rango, command=self.al_cambiar_slider); self.slider_rango.pack(fill='x', pady=2)
        self.etiqueta_rango = ttk.Label(frame_edicion, text="Rango: -"); self.etiqueta_rango.pack()
        ttk.Label(frame_edicion, text="Orientación (deg):").pack(pady=(4,0))
        self.var_orientacion = tk.DoubleVar(); self.slider_orientacion = ttk.Scale(frame_edicion, from_=0, to=360, orient='horizontal', variable=self.var_orientacion, command=self.al_cambiar_slider); self.slider_orientacion.pack(fill='x', pady=2)
        self.etiqueta_orientacion = ttk.Label(frame_edicion, text="Orient: -"); self.etiqueta_orientacion.pack()

        frame_plan = ttk.Labelframe(self.menu_frame, text="🛣️ A* y Robot (Inflado)", padding=8)
        frame_plan.pack(fill='x', pady=5, padx=6)
        ttk.Label(frame_plan, text="Tamaño celda:").pack(pady=(0,0))
        self.entrada_celda = ttk.Entry(frame_plan); self.entrada_celda.insert(0,str(self.tamano_celda)); self.entrada_celda.pack(fill='x', pady=2)
        ttk.Label(frame_plan, text="Radio Robot:").pack(pady=(4,0))
        self.entrada_radio = ttk.Entry(frame_plan); self.entrada_radio.insert(0,str(self.radio_robot)); self.entrada_radio.pack(fill='x', pady=2)
        ttk.Button(frame_plan, text="🛡️ Aplicar Inflado", command=self.aplicar_inflado).pack(fill='x', pady=4)
        ttk.Button(frame_plan, text="📐 Planificar ruta (A*)", command=self.dialogo_planear_ruta).pack(fill='x', pady=4)
        ttk.Button(frame_plan, text="🤖 Simular ruta", command=self.simular_ruta).pack(fill='x', pady=4)

        frame_sim = ttk.Labelframe(self.menu_frame, text="🚨 Intruso y Cobertura", padding=8)
        frame_sim.pack(fill='x', pady=5, padx=6)
        ttk.Button(frame_sim, text="🚶 Dibujar ruta intruso", command=self.fijar_modo_dibujar_intruso).pack(fill='x', pady=2)
        ttk.Button(frame_sim, text="🏃 Simular intruso", command=self.simular_intruso).pack(fill='x', pady=2)
        ttk.Button(frame_sim, text="📊 Calcular Cobertura", command=self.verificar_cobertura).pack(fill='x', pady=4)

        frame_util = ttk.Labelframe(self.menu_frame, text="Limpiar / Opciones", padding=8)
        frame_util.pack(fill='x', pady=5, padx=6)
        ttk.Button(frame_util, text="🧹 Limpiar todo", command=self.limpiar_todo).pack(fill='x', pady=2)
        ttk.Button(frame_util, text="🔁 Recalcular visibilidad", command=self._dibujar_todo).pack(fill='x', pady=2)

        self.estado = ttk.Label(self.menu_frame, text="Listo", wraplength=260); self.estado.pack(pady=6, padx=6)

    # ---------------------------
    # Modos y eventos
    # ---------------------------
    def fijar_modo_dibujar_obstaculo(self):
        self.modo='dibujar_obstaculo'; self.estado.config(text="Modo: Dibujar Obstáculo. Clic para añadir vértices.")

    def finalizar_obstaculo(self):
        if len(self.poligono_actual) >= 3:
            self.obstaculos.append(self.poligono_actual)
            self.poligono_actual=[]
        self.modo=None; self._dibujar_todo(); self.estado.config(text="Obstáculo finalizado.")

    def fijar_modo_colocar_camara(self):
        self.modo='colocar_camara'; self.estado.config(text="Modo: Colocar Cámara. Clic para añadir.")

    def habilitar_modo_seleccion(self):
        self.modo='seleccionar_camara'; self.estado.config(text="Modo: Selección/Mover. Clic en cámara para editar/mover.")

    def fijar_modo_dibujar_intruso(self):
        self.modo='dibujar_intruso'; self.ruta_intruso=[] ; self.estado.config(text="Modo: Ruta Intruso. Clic para añadir puntos.")

    def _camara_cerca_de_punto(self, pt, umbral=3.0):
        for i, cam in enumerate(self.camaras):
            if distancia((cam['x'], cam['y']), pt) < umbral: return i
        return None

    def seleccionar_camara(self, index):
        self.indice_cam_seleccionada = index
        cam = self.camaras[index]
        self.var_fov.set(cam['fov']); self.var_rango.set(cam['rango']); self.var_orientacion.set(cam['orientacion'])
        self.etiqueta_fov.config(text=f"FOV: {cam['fov']:.1f}")
        self.etiqueta_rango.config(text=f"Rango: {cam['rango']:.1f}")
        self.etiqueta_orientacion.config(text=f"Orient: {cam['orientacion']:.1f}")
        self._dibujar_todo()

    def al_cambiar_slider(self, *args):
        if self.indice_cam_seleccionada != -1:
            cam = self.camaras[self.indice_cam_seleccionada]
            cam['fov'] = float(self.var_fov.get()); cam['rango'] = float(self.var_rango.get()); cam['orientacion'] = float(self.var_orientacion.get())
            self.etiqueta_fov.config(text=f"FOV: {cam['fov']:.1f}")
            self.etiqueta_rango.config(text=f"Rango: {cam['rango']:.1f}")
            self.etiqueta_orientacion.config(text=f"Orient: {cam['orientacion']:.1f}")
            self._dibujar_todo()

    def al_rueda(self, evento):
        if self.indice_cam_seleccionada != -1:
            cam = self.camaras[self.indice_cam_seleccionada]
            try:
                delta = 5.0 if evento.button == 'up' else -5.0
            except Exception:
                # algunos backends usan event.step
                delta = 5.0 if getattr(evento, "step", 0) > 0 else -5.0
            cam['orientacion'] = (cam['orientacion'] + delta) % 360
            self.var_orientacion.set(cam['orientacion'])
            self.al_cambiar_slider()

    def al_clic(self, evento):
        if evento.inaxes != self.ax: return
        x,y = evento.xdata, evento.ydata
        # selección/arrastre de cámaras
        if self.modo == 'seleccionar_camara' or self.indice_cam_seleccionada != -1:
            idx = self._camara_cerca_de_punto((x,y))
            if idx is not None:
                self.seleccionar_camara(idx)
                self.arrastrando = True
                cam = self.camaras[idx]
                self.desplazamiento_arrastre = (cam['x'] - x, cam['y'] - y)
                if self.modo == 'seleccionar_camara':
                    self.estado.config(text=f"Cámara {idx} seleccionada. Arrastra para mover, usa la rueda para rotar.")
                return
            if self.modo == 'seleccionar_camara' and idx is None:
                self.indice_cam_seleccionada = -1
                self._dibujar_todo()

        # dibujo
        if self.modo == 'dibujar_obstaculo':
            self.poligono_actual.append((x,y))
            self._dibujar_todo()
        elif self.modo == 'colocar_camara':
            self.cascara_convexa = []
            cam = {'x':x,'y':y,'fov':90.0,'rango':60.0,'orientacion':0.0,'nombre':f"cam{len(self.camaras)}"}
            self.camaras.append(cam)
            self.estado.config(text=f"Cámara {cam['nombre']} colocada")
            self._dibujar_todo()
        elif self.modo == 'dibujar_intruso':
            self.ruta_intruso.append((x,y))
            self._dibujar_todo()

    def al_soltar(self, evento):
        if self.arrastrando:
            self.arrastrando = False
            self._dibujar_todo()

    def al_mover(self, evento):
        if not self.arrastrando or evento.inaxes != self.ax: return
        x,y = evento.xdata, evento.ydata
        if self.indice_cam_seleccionada != -1:
            self.cascara_convexa = []
            cam = self.camaras[self.indice_cam_seleccionada]
            newx = x + self.desplazamiento_arrastre[0]
            newy = y + self.desplazamiento_arrastre[1]
            xmin,ymin,xmax,ymax = LIMITES_MAPA
            cam['x'] = max(xmin, min(xmax, newx))
            cam['y'] = max(ymin, min(ymax, newy))
            self._dibujar_todo()
            self.estado.config(text=f"Mover cámara {self.indice_cam_seleccionada} -> ({cam['x']:.1f},{cam['y']:.1f})")

    # ---------------------------
    # Planificación / Simulación
    # ---------------------------
    def aplicar_inflado(self):
        try:
            self.tamano_celda = float(self.entrada_celda.get())
            self.radio_robot = float(self.entrada_radio.get())
            if self.tamano_celda <= 0 or self.radio_robot < 0: raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Ingrese valores numéricos válidos (>0 para celda, >=0 para radio).")
            return

        celdas_inflado = math.ceil(self.radio_robot / self.tamano_celda)
        grilla, info = obstaculos_a_grilla(self.obstaculos, LIMITES_MAPA, self.tamano_celda)
        self.inflada = dilatar_grilla(grilla, celdas_inflado)
        self.grilla = grilla
        self.info_grilla = info
        self._dibujar_todo(dibujar_inflado=True)
        self.estado.config(text=f"Inflado aplicado. Celda: {self.tamano_celda}, Radio: {self.radio_robot}")

    def dialogo_planear_ruta(self):
        if self.inflada is None:
            messagebox.showwarning("Advertencia", "Primero aplique el Inflado (se necesita la grilla).")
            return

        dialogo = tk.Toplevel(self.raiz)
        dialogo.title("Planificar Ruta A*")

        tk.Label(dialogo, text="X Inicial:").grid(row=0, column=0); e1=tk.Entry(dialogo); e1.grid(row=0, column=1)
        tk.Label(dialogo, text="Y Inicial:").grid(row=1, column=0); e2=tk.Entry(dialogo); e2.grid(row=1, column=1)
        tk.Label(dialogo, text="X Final:").grid(row=2, column=0); e3=tk.Entry(dialogo); e3.grid(row=2, column=1)
        tk.Label(dialogo, text="Y Final:").grid(row=3, column=0); e4=tk.Entry(dialogo); e4.grid(row=3, column=1)

        def planear():
            try:
                xi,yi,xf,yf = float(e1.get()), float(e2.get()), float(e3.get()), float(e4.get())
                xmin,ymin,nx,ny = self.info_grilla; celda=self.tamano_celda

                sx = int((xi - xmin) / celda); sy = int((yi - ymin) / celda)
                gx = int((xf - xmin) / celda); gy = int((yf - ymin) / celda)

                camino = astar_grilla(self.inflada, (sx, sy), (gx, gy))

                if camino:
                    self.coordenadas_camino = [ (xmin + (p[0]+0.5)*celda, ymin + (p[1]+0.5)*celda) for p in camino ]
                    self._dibujar_todo(dibujar_inflado=True, dibujar_camino=True)
                    self.estado.config(text=f"Ruta A* encontrada con {len(camino)} pasos.")
                else:
                    self.coordenadas_camino = []
                    messagebox.showerror("Error", "No se encontró un camino válido.")

                dialogo.destroy()
            except Exception as e:
                messagebox.showerror("Error", f"Error de entrada: {e}")

        tk.Button(dialogo, text="Planear", command=planear).grid(row=4, column=0, columnspan=2)

    def simular_ruta(self):
        if not self.coordenadas_camino:
            messagebox.showwarning("Advertencia", "Primero planifique una ruta A*.")
            return

        # Si ya estaba animando, detener con seguridad
        if self._ruta_animando:
            if self._id_after_ruta:
                try:
                    self.raiz.after_cancel(self._id_after_ruta)
                except Exception:
                    pass
                self._id_after_ruta = None
            self._ruta_animando = False
            self.estado.config(text="Simulación de ruta detenida.")
            return

        self._ruta_animando = True
        self._indice_ruta = 0
        self.estado.config(text="Simulando ruta...")
        self._animar_ruta()

    def _animar_ruta(self):
        # Caso de finalizar o cancelar
        if not self._ruta_animando or self._indice_ruta >= len(self.coordenadas_camino):
            self._ruta_animando = False
            self.estado.config(text="Simulación de ruta finalizada.")
            # eliminar marcador y línea con seguridad
            if hasattr(self, "_marcador_ruta") and self._marcador_ruta:
                try:
                    if self._marcador_ruta in self.ax.collections:
                        self._marcador_ruta.remove()
                except Exception:
                    try: self._marcador_ruta.remove()
                    except: pass
            if hasattr(self, "_linea_cam_detectora") and self._linea_cam_detectora:
                try:
                    if self._linea_cam_detectora in self.ax.lines:
                        self._linea_cam_detectora.remove()
                except Exception:
                    try: self._linea_cam_detectora.remove()
                    except: pass
            self._marcador_ruta = None; self._linea_cam_detectora = None
            self._dibujar_todo(dibujar_inflado=True, dibujar_camino=True)
            return

        pt = self.coordenadas_camino[self._indice_ruta]

        detectado = False
        cam_detectora = None
        for cam in self.camaras:
            poly = poligono_visibilidad_desde_camara(cam, self.obstaculos, n_muestras=72)
            if poly and punto_en_poligono(pt, poly):
                detectado = True
                cam_detectora = (cam['x'], cam['y'])
                break

        color = 'green' if not detectado else 'red'

        # remover marcador previo con seguridad
        if hasattr(self, "_marcador_ruta") and self._marcador_ruta:
            try:
                if self._marcador_ruta in self.ax.collections:
                    self._marcador_ruta.remove()
            except Exception:
                try: self._marcador_ruta.remove()
                except: pass

        # dibujar nuevo marcador
        try:
            self._marcador_ruta = self.ax.scatter([pt[0]], [pt[1]], c=color, s=150, marker='D', edgecolors='black', linewidths=1.5, zorder=6)
        except Exception:
            # fallback simplificado
            self._marcador_ruta, = self.ax.plot([pt[0]], [pt[1]], 'D')

        # remover línea previa con seguridad
        if hasattr(self, "_linea_cam_detectora") and self._linea_cam_detectora:
            try:
                if self._linea_cam_detectora in self.ax.lines:
                    self._linea_cam_detectora.remove()
            except Exception:
                try: self._linea_cam_detectora.remove()
                except: pass
            self._linea_cam_detectora = None

        if detectado and cam_detectora is not None:
            try:
                self._linea_cam_detectora, = self.ax.plot([cam_detectora[0], pt[0]], [cam_detectora[1], pt[1]], linestyle='--', linewidth=1.5, zorder=5)
            except Exception:
                # fallback
                l, = self.ax.plot([cam_detectora[0], pt[0]], [cam_detectora[1], pt[1]])
                self._linea_cam_detectora = l
            self.estado.config(text=f"Ruta: Paso {self._indice_ruta} | 🚨 DETECTADO!")
        else:
            self.estado.config(text=f"Ruta: Paso {self._indice_ruta}")

        self.canvas.draw()
        self._indice_ruta += 1
        # agendar siguiente iteración con seguridad
        try:
            if self._id_after_ruta:
                try:
                    self.raiz.after_cancel(self._id_after_ruta)
                except Exception:
                    pass
            self._id_after_ruta = self.raiz.after(120, self._animar_ruta)
        except Exception:
            # en caso de error con after, detenemos
            self._ruta_animando = False
            self._id_after_ruta = None

    def simular_intruso(self):
        if not self.ruta_intruso:
            messagebox.showwarning("Advertencia", "Primero dibuje una ruta para el intruso.")
            return

        if self._intruso_animando:
            if self._id_after_intruso:
                try:
                    self.raiz.after_cancel(self._id_after_intruso)
                except Exception:
                    pass
                self._id_after_intruso = None
            self._intruso_animando = False
            self.estado.config(text="Simulación de intruso detenida.")
            return

        self._intruso_animando = True
        self._indice_intruso = 0
        self._intruso_detectado_cualquiera = False
        self.estado.config(text="Simulando intruso...")
        self._animar_intruso()

    def _animar_intruso(self):
        if not self._intruso_animando or self._indice_intruso >= len(self.ruta_intruso):
            self._intruso_animando = False
            self.estado.config(text=f"Simulación de intruso finalizada. Detectado: {'Sí' if self._intruso_detectado_cualquiera else 'No'}")
            if hasattr(self, "_marcador_intruso") and self._marcador_intruso:
                try:
                    if self._marcador_intruso in self.ax.collections:
                        self._marcador_intruso.remove()
                except Exception:
                    try: self._marcador_intruso.remove()
                    except: pass
            if hasattr(self, "_linea_intruso_detectora") and self._linea_intruso_detectora:
                try:
                    if self._linea_intruso_detectora in self.ax.lines:
                        self._linea_intruso_detectora.remove()
                except Exception:
                    try: self._linea_intruso_detectora.remove()
                    except: pass
            self._marcador_intruso = None; self._linea_intruso_detectora = None
            self._dibujar_todo()
            return

        pt = self.ruta_intruso[self._indice_intruso]

        detectado = False
        cam_detectora = None
        for cam in self.camaras:
            poly = poligono_visibilidad_desde_camara(cam, self.obstaculos, n_muestras=72)
            if poly and punto_en_poligono(pt, poly):
                detectado = True
                self._intruso_detectado_cualquiera = True
                cam_detectora = (cam['x'], cam['y'])
                break

        color = 'blue' if not detectado else 'red'

        if hasattr(self, "_marcador_intruso") and self._marcador_intruso:
            try:
                if self._marcador_intruso in self.ax.collections:
                    self._marcador_intruso.remove()
            except Exception:
                try: self._marcador_intruso.remove()
                except: pass

        try:
            self._marcador_intruso = self.ax.scatter([pt[0]], [pt[1]], c=color, s=100, marker='s', edgecolors='black', linewidths=1.0, zorder=6)
        except Exception:
            self._marcador_intruso, = self.ax.plot([pt[0]], [pt[1]], 's')

        if hasattr(self, "_linea_intruso_detectora") and self._linea_intruso_detectora:
            try:
                if self._linea_intruso_detectora in self.ax.lines:
                    self._linea_intruso_detectora.remove()
            except Exception:
                try: self._linea_intruso_detectora.remove()
                except: pass
            self._linea_intruso_detectora = None

        if detectado and cam_detectora is not None:
            try:
                self._linea_intruso_detectora, = self.ax.plot([cam_detectora[0], pt[0]], [cam_detectora[1], pt[1]], linestyle='--', linewidth=1.5, zorder=5)
            except Exception:
                l, = self.ax.plot([cam_detectora[0], pt[0]], [cam_detectora[1], pt[1]])
                self._linea_intruso_detectora = l
            self.estado.config(text=f"Intruso: Paso {self._indice_intruso} | 🚨 DETECTADO!")
        else:
            self.estado.config(text=f"Intruso: Paso {self._indice_intruso}")

        self.canvas.draw()
        self._indice_intruso += 1
        try:
            if self._id_after_intruso:
                try:
                    self.raiz.after_cancel(self._id_after_intruso)
                except Exception:
                    pass
            self._id_after_intruso = self.raiz.after(150, self._animar_intruso)
        except Exception:
            self._intruso_animando = False
            self._id_after_intruso = None

    def verificar_cobertura(self):
        pct, huecos = porcentaje_cobertura(self.obstaculos, self.camaras, celda=self.tamano_celda)
        self.mostrar_huecos = huecos
        self._dibujar_todo(mostrar_huecos=True)
        self.estado.config(text=f"Cobertura calculada: {pct:.2f}%. Mostrando {len(huecos)} huecos.")

    # ---------------------------
    # QuickHull y utilidades
    # ---------------------------
    def calcular_quickhull(self):
        if len(self.camaras) < 3:
            messagebox.showwarning("QuickHull", "Necesitas al menos 3 cámaras para calcular la Cáscara Convexa.")
            self.cascara_convexa = []
            self._dibujar_todo()
            return

        puntos_camaras = [(cam['x'], cam['y']) for cam in self.camaras]
        self.cascara_convexa = quickhull(puntos_camaras)
        self._dibujar_todo(dibujar_quickhull=True)
        self.estado.config(text=f"Cáscara Convexa calculada con {len(self.cascara_convexa)} vértices.")

    def limpiar_todo(self):
        # cancelar timers con seguridad
        if self._id_after_ruta:
            try: self.raiz.after_cancel(self._id_after_ruta)
            except: pass
            self._id_after_ruta = None; self._ruta_animando = False
        if self._id_after_intruso:
            try: self.raiz.after_cancel(self._id_after_intruso)
            except: pass
            self._id_after_intruso = None; self._intruso_animando = False

        self.obstaculos=[]; self.poligono_actual=[]; self.camaras=[]; self.ruta_intruso=[]
        self.grilla=None; self.inflada=None; self.coordenadas_camino=[]
        self.mostrar_huecos=[]; self.indice_cam_seleccionada=-1
        self.cascara_convexa = []

        # eliminar marcadores/lineas con seguridad
        for attr in ("_marcador_ruta","_linea_cam_detectora","_marcador_intruso","_linea_intruso_detectora"):
            obj = getattr(self, attr, None)
            if obj:
                try:
                    if hasattr(obj, 'remove'):
                        obj.remove()
                except Exception:
                    pass
                try:
                    setattr(self, attr, None)
                except:
                    pass

        self._dibujar_base(); self.estado.config(text="Datos limpiados")

    # ---------------------------
    # Dibujo
    # ---------------------------
    def _dibujar_base(self):
        self.ax.clear()
        self.ax.set_facecolor('#F0F0F0')
        xmin,ymin,xmax,ymax = LIMITES_MAPA
        self.ax.set_xlim(xmin,xmax); self.ax.set_ylim(ymin,ymax)
        self.ax.set_aspect('equal','box')
        self.ax.set_title("GeoVision Interactivo - QuickHull y A* con Diagonales", fontsize=12)
        self.ax.set_xlabel("Eje X"); self.ax.set_ylabel("Eje Y")
        self.ax.grid(True, linestyle=':', alpha=0.7)
        self.canvas.draw()

    def _dibujar_todo(self, mostrar_huecos=False, dibujar_inflado=False, dibujar_camino=False, dibujar_quickhull=False):
        self._dibujar_base()

        # QuickHull
        if dibujar_quickhull and self.cascara_convexa:
            puntos = self.cascara_convexa
            xs,ys = zip(*puntos)
            try:
                self.ax.plot(xs + (xs[0],), ys + (ys[0],), color='red', linestyle='--', linewidth=2.5, zorder=4)
                self.ax.fill(xs + (xs[0],), ys + (ys[0],), color='red', alpha=0.1, zorder=3)
            except Exception:
                pass

        # Obstáculos
        for poly in self.obstaculos:
            xs,ys = zip(*poly)
            self.ax.plot(xs + (xs[0],), ys + (ys[0],), color='#333333', linewidth=1.5)
            self.ax.fill(xs + (xs[0],), ys + (ys[0],), color='#A9A9A9', alpha=0.8, zorder=1)

        # Poligono actual
        if self.poligono_actual:
            xs,ys = zip(*self.poligono_actual); self.ax.plot(xs, ys, '--o', color='#1E90FF', linewidth=1.5, zorder=2)

        # Cámaras y cobertura
        for i,cam in enumerate(self.camaras):
            wedge = poligono_visibilidad_desde_camara(cam, self.obstaculos, n_muestras=120)
            if wedge:
                wx,wy = zip(*wedge)
                alpha = 0.18 if i != self.indice_cam_seleccionada else 0.3
                try:
                    self.ax.fill(wx + (wx[0],), wy + (wy[0],), color='#00FFFF', alpha=alpha, zorder=2)
                    self.ax.plot(wx + (wx[0],), wy + (wy[0],), color='#008B8B', linewidth=0.5, zorder=2)
                except Exception:
                    pass
            color = 'red' if i == self.indice_cam_seleccionada else 'blue'
            size = 80 if i == self.indice_cam_seleccionada else 40
            try:
                self.ax.scatter([cam['x']],[cam['y']], c=color, s=size, edgecolors='black', linewidths=1.0, zorder=5)
            except Exception:
                self.ax.plot(cam['x'], cam['y'], 'o')
            self.ax.text(cam['x']+0.6, cam['y']+0.6, str(i), color='black', fontsize=9, zorder=6)
            orient = math.radians(cam.get('orientacion',0))
            rng_line = min(cam.get('rango',60), 10)
            ex = cam['x'] + math.cos(orient)*rng_line
            ey = cam['y'] + math.sin(orient)*rng_line
            self.ax.plot([cam['x'], ex], [cam['y'], ey], color='red' if i == self.indice_cam_seleccionada else 'black', linewidth=1.5, zorder=5)

        # Inflado (grilla)
        if dibujar_inflado and self.inflada is not None:
            xmin,ymin,nx,ny = self.info_grilla; celda=self.tamano_celda
            ys,xs = np.nonzero(self.inflada)
            xs_c=[]; ys_c=[]
            for i,j in zip(ys,xs):
                cx = xmin + (j+0.5)*celda; cy = ymin + (i+0.5)*celda
                xs_c.append(cx); ys_c.append(cy)
            self.ax.scatter(xs_c, ys_c, s=5, c='#FF8C00', alpha=0.5, zorder=0)

        # Ruta planificada
        if dibujar_camino and self.coordenadas_camino:
            xs,ys = zip(*self.coordenadas_camino)
            self.ax.plot(xs, ys, '-', color='magenta', linewidth=2, zorder=3)
            self.ax.plot(xs, ys, 'o', color='purple', markersize=3, zorder=4)

        # Ruta intruso
        if self.ruta_intruso:
            xs,ys = zip(*self.ruta_intruso)
            self.ax.plot(xs, ys, '--', color='#FFA500', linewidth=1.5, zorder=3)
            self.ax.plot(xs, ys, 'o', color='#B8860B', markersize=4, zorder=4)

        # Huecos de cobertura
        if mostrar_huecos and self.mostrar_huecos:
            try:
                hx,hy = zip(*self.mostrar_huecos)
                self.ax.scatter(hx, hy, s=12, marker='x', c='red', alpha=0.9, zorder=5)
            except Exception:
                pass

        if not self._ruta_animando and not self._intruso_animando:
            self.canvas.draw()

# ---------------------------
# Helper de Cobertura
# ---------------------------
def porcentaje_cobertura(obstaculos, camaras, limites=LIMITES_MAPA, celda=2.0):
    xmin,ymin,xmax,ymax = limites
    xs = np.arange(xmin + celda/2, xmax, celda)
    ys = np.arange(ymin + celda/2, ymax, celda)
    total=0; cubierto=0; huecos=[]
    for y in ys:
        for x in xs:
            pt=(x,y); total+=1; visible=False
            for cam in camaras:
                poly = poligono_visibilidad_desde_camara(cam, obstaculos, n_muestras=72)
                if poly and punto_en_poligono(pt, poly):
                    visible=True; break
            if visible: cubierto+=1
            else: huecos.append(pt)
    pct = (cubierto/total)*100 if total>0 else 0.0
    return pct, huecos

# ---------------------------
# Ejecutar la app
# ---------------------------
if __name__ == "__main__":
    raiz = tk.Tk()
    app = GeoVisionApp(raiz)
    raiz.mainloop()
