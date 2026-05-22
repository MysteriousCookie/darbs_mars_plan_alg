"""
Šī programma apstrādā VIENU UN TO PAŠU ceļu, kas iemūžināts ar
DAŽĀDIEM YOLO modeļiem (YOLOv5, YOLOv8, u.c.), un salīdzina:

  - Cik bedres katrs modelis atrod
  - Kāds ir maršruts katrā gadījumā
  - Cik labas ir kopējās izmaksas
  - Cik daudz režģa šūnu ir bedrēs

DARBPLŪSMA:
    1. Sarakstā definēti video faili (katrs apstrādāts ar citu modeli)
    2. Programma katram:
        a) Izvelk zilās YOLO bounding box
        b) Izveido 100x20 režģi
        c) Atrod A* maršrutu
    3. Saglabā individuālas vizualizācijas KATRAM modelim
    4. Saglabā KOPĒJU salīdzinājuma attēlu (visi blakus)
    5. Saglabā CSV ar kvantitatīviem rādītājiem

Atkarības:
    pip install opencv-python numpy matplotlib
"""

import os
import json
import csv
import heapq
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

# === KONFIGURĀCIJA ===

# MODEĻU SARAKSTS 
# Katrs ieraksts: (modeļa_nosaukums, video_celš)
MODELI = [
    ("YOLOv5",  "videotest_yolov5.mp4"),
    ("YOLOv8",  "videotest_yolov8.mp4"),
    ("YOLOv11",  "videotest_yolov11.mp4"),
]

# Video apstrāde 
KADRU_INTERVALS = 5            # apstrādā katru N-to kadru
                                # mazāks = vairāk datu, lēnāks
                                # 5 = labs kompromiss

# ROI : kuras kadra daļas ir ceļš
# Vērtības % no kadra augstuma (0 = augša, 1 = apakša)
ROI_AUGSAS_LIMIT = 0.40
ROI_APAKSAS_LIMIT = 0.65

# Zilās krāsas detekcija (YOLO bounding box krāsa)
ZILS_HSV_APAKS = (100, 150, 100)
ZILS_HSV_AUGSA = (130, 255, 255)
MIN_BEDRES_LAUKUMS = 200       # min pikseļu skaits, lai uzskatītu par bedri

# Režģa izmērs
REGIS_RINDAS = 100             # ceļa garumā (vairāk = sīkāka detaļa)
REGIS_KOLONNAS = 20            # joslas platumā

# Svari (saskaņā ar oriģinālo A* metodiku)
SVARI = {
    'labs':      1,
    'maza':      3,
    'izteikta':  6,
    'slikts':   10,
}

# Sliekšņi: cik daudz % šūnas aizpilda bedre
# Pielāgots lielākam režģim (100x20=mazākas šūnas=zemāki sliekšņi)
LAUKUMA_SLIEKSNI = {
    'labs':     0.00,
    'maza':     0.03,
    'izteikta': 0.12,
    'slikts':   0.30,
}

# A* sākuma un beigu punkti
SAKUMS = (0, REGIS_KOLONNAS // 2)
BEIGAS = (REGIS_RINDAS - 1, REGIS_KOLONNAS // 2)

# Izvades mape
IZVADES_MAPE = "salidzinajums"

# Vizualizācijas krāsas
KRASAS = {
    1:  '#2ecc71',
    3:  '#f1c40f',
    6:  '#e67e22',
    10: '#e74c3c',
}


# === 1. ZILĀS KRĀSAS BEDRU EKSTRAKCIJA  ===

def atrast_bedres_kadra(kadrs: np.ndarray) -> list:
    """Atrod zilos YOLO bounding box kadrā."""
    hsv = cv2.cvtColor(kadrs, cv2.COLOR_BGR2HSV)
    maska = cv2.inRange(hsv, np.array(ZILS_HSV_APAKS), np.array(ZILS_HSV_AUGSA))
    
    # Morfoloģiskā aizvēršana savieno tuvas detaļas 
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    maska = cv2.morphologyEx(maska, cv2.MORPH_CLOSE, kernel)
    
    kontūras, _ = cv2.findContours(maska, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    bedres = []
    for k in kontūras:
        if cv2.contourArea(k) < MIN_BEDRES_LAUKUMS:
            continue
        x, y, w, h = cv2.boundingRect(k)
        bedres.append({
            'x1': x, 'y1': y, 'x2': x + w, 'y2': y + h,
            'centrs_x': x + w // 2, 'centrs_y': y + h // 2,
            'platums': w, 'augstums': h,
        })
    return bedres

# ===  2. KADRA DATU PIEVIENOŠANA REŽĢIM  ===

def pievienot_kadra_datus(regis_uzkr: np.ndarray, rinda: int,
                          h: int, w: int, bedres: list,
                          regis_kolonnas: int):
    """Pievieno viena kadra bedres lielajam režģa uzkrājumam."""
    roi_y_sak = int(h * ROI_AUGSAS_LIMIT)
    roi_y_beig = int(h * ROI_APAKSAS_LIMIT)
    roi_augstums = roi_y_beig - roi_y_sak
    kolonnas_platums = w / regis_kolonnas
    
    for b in bedres:
        # pārbauda, vai bedres centrs ir uz ceļa
        if not (roi_y_sak <= b['centrs_y'] <= roi_y_beig):
            continue
        
        kol_sak = max(0, int(b['x1'] / kolonnas_platums))
        kol_beig = min(regis_kolonnas - 1, int(b['x2'] / kolonnas_platums))
        
        for kol in range(kol_sak, kol_beig + 1):
            sx_sak = kol * kolonnas_platums
            sx_beig = (kol + 1) * kolonnas_platums
            
            parkl_x = max(0, min(b['x2'], sx_beig) - max(b['x1'], sx_sak))
            dx = parkl_x / kolonnas_platums
            
            parkl_y = max(0, min(b['y2'], roi_y_beig) -
                              max(b['y1'], roi_y_sak))
            dy = parkl_y / roi_augstums
            
            regis_uzkr[rinda, kol] = max(regis_uzkr[rinda, kol], dx * dy)


def pārvērst_uz_svariem(uzkr: np.ndarray) -> np.ndarray:
    regis = np.ones_like(uzkr, dtype=int) * SVARI['labs']
    for i in range(uzkr.shape[0]):
        for j in range(uzkr.shape[1]):
            v = uzkr[i, j]
            if v >= LAUKUMA_SLIEKSNI['slikts']:
                regis[i, j] = SVARI['slikts']
            elif v >= LAUKUMA_SLIEKSNI['izteikta']:
                regis[i, j] = SVARI['izteikta']
            elif v >= LAUKUMA_SLIEKSNI['maza']:
                regis[i, j] = SVARI['maza']
    return regis


# ===  3. A* ALGORITMS  ===

def a_zvaigzne(regis, sakums, beigas):
    rindas, kolonnas = regis.shape
    counter = 0
    atvertais = [(0, counter, sakums)]
    no_kurienes = {}
    g_score = {sakums: 0}
    apmeklets = set()
    virzieni = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    while atvertais:
        _, _, pas = heapq.heappop(atvertais)
        if pas in apmeklets:
            continue
        apmeklets.add(pas)
        
        if pas == beigas:
            marsruts = [pas]
            while pas in no_kurienes:
                pas = no_kurienes[pas]
                marsruts.append(pas)
            marsruts.reverse()
            return marsruts, g_score[beigas], len(apmeklets)
        
        for di, dj in virzieni:
            kaim = (pas[0] + di, pas[1] + dj)
            if not (0 <= kaim[0] < rindas and 0 <= kaim[1] < kolonnas):
                continue
            iesp = g_score[pas] + regis[kaim[0], kaim[1]]
            if kaim not in g_score or iesp < g_score[kaim]:
                no_kurienes[kaim] = pas
                g_score[kaim] = iesp
                f = iesp + abs(kaim[0] - beigas[0]) + abs(kaim[1] - beigas[1])
                counter += 1
                heapq.heappush(atvertais, (f, counter, kaim))
    
    return None, float('inf'), len(apmeklets)


# ===  4. VIENA VIDEO APSTRĀDE  ===

def apstradat_video(modela_nosaukums: str, video_celš: str) -> dict:
    """Apstrādā vienu video un atgriež rezultātu vārdnīcu."""
    print(f"\n{'='*60}")
    print(f"APSTRĀDĀJU: {modela_nosaukums}  ({video_celš})")
    print(f"{'='*60}")
    
    if not os.path.exists(video_celš):
        print(f"BRĪDINĀJUMS: Nav atrasts {video_celš} — izlaižam")
        return None
    
    cap = cv2.VideoCapture(video_celš)
    if not cap.isOpened():
        print(f"Nevar atvērt: {video_celš}")
        return None
    
    kopa_kadru = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {kopa_kadru} kadri, {fps:.1f} FPS, {w}x{h}")
    
    apstrādājamie = kopa_kadru // KADRU_INTERVALS
    kadri_uz_rindu = max(1, apstrādājamie // REGIS_RINDAS)
    print(f"Apstrādāsim ~{apstrādājamie} kadrus, {kadri_uz_rindu} kadri uz režģa rindu")
    
    regis_uzkr = np.zeros((REGIS_RINDAS, REGIS_KOLONNAS), dtype=float)
    
    kadra_nr = 0
    apstrādāti = 0
    kopa_bedru = 0
    piemera_kadrs = None
    
    while True:
        ret, kadrs = cap.read()
        if not ret:
            break
        kadra_nr += 1
        if kadra_nr % KADRU_INTERVALS != 0:
            continue
        
        bedres = atrast_bedres_kadra(kadrs)
        kopa_bedru += len(bedres)
        
        rinda = min(REGIS_RINDAS - 1, apstrādāti // kadri_uz_rindu)
        pievienot_kadra_datus(regis_uzkr, rinda, h, w, bedres, REGIS_KOLONNAS)
        
        # Saglabā pirmo kadru ar bedrēm kā piemēru
        if piemera_kadrs is None and len(bedres) > 0:
            piemera_kadrs = (kadrs.copy(), bedres)
        
        apstrādāti += 1
    
    cap.release()
    
    # to svari
    regis = pārvērst_uz_svariem(regis_uzkr)
    
    # A* maršruts
    marsruts, izmaksas, apmeklets = a_zvaigzne(regis, SAKUMS, BEIGAS)
    
    # Statistika
    statistika = {
        'modelis': modela_nosaukums,
        'video': video_celš,
        'apstradati_kadri': apstrādāti,
        'kopa_bedru_detekcijas': kopa_bedru,
        'vid_bedru_uz_kadru': round(kopa_bedru / max(1, apstrādāti), 2),
        'labas_sunas': int(np.sum(regis == 1)),
        'mazas_bedres': int(np.sum(regis == 3)),
        'izteiktas_bedres': int(np.sum(regis == 6)),
        'sliktie_posmi': int(np.sum(regis == 10)),
        'kopa_sliktu_sunu': int(np.sum(regis > 1)),
        'kopa_sliktu_proc': round(100 * np.sum(regis > 1) / regis.size, 1),
        'marsruta_garums': len(marsruts) if marsruts else 0,
        'marsruta_izmaksas': int(izmaksas) if marsruts else -1,
        'apmekletas_sunas': apmeklets,
    }
    
    if marsruts:
        ms = [int(regis[r, c]) for r, c in marsruts]
        statistika['marsruts_cauri_labam'] = ms.count(1)
        statistika['marsruts_cauri_mazam'] = ms.count(3)
        statistika['marsruts_cauri_izteiktam'] = ms.count(6)
        statistika['marsruts_cauri_sliktam'] = ms.count(10)
    
    print(f"\nRezultāti:")
    print(f"  Bedru detekcijas:  {kopa_bedru}")
    print(f"  Sliktas šūnas:     {statistika['kopa_sliktu_sunu']}/{regis.size} "
          f"({statistika['kopa_sliktu_proc']}%)")
    if marsruts:
        print(f"  Maršruta izmaksas: {statistika['marsruta_izmaksas']}")
        print(f"  Maršruta garums:   {statistika['marsruta_garums']} šūnas")
    
    return {
        'statistika': statistika,
        'regis': regis,
        'marsruts': marsruts,
        'piemera_kadrs': piemera_kadrs,
    }


# ===  5. VIZUALIZĀCIJA  ===

def vizualizet_individualu(rezultats: dict, izvades_celš: str):
    """Saglabā vienu modeli kā atsevišķu attēlu."""
    regis = rezultats['regis']
    marsruts = rezultats['marsruts']
    stat = rezultats['statistika']
    
    unikalie = sorted(set(regis.flatten().tolist()) | set(KRASAS.keys()))
    krasas = [KRASAS.get(s, '#888888') for s in unikalie]
    cmap = ListedColormap(krasas)
    robezas = [unikalie[0] - 0.5]
    for i in range(len(unikalie) - 1):
        robezas.append((unikalie[i] + unikalie[i+1]) / 2)
    robezas.append(unikalie[-1] + 0.5)
    norm = BoundaryNorm(robezas, cmap.N)
    
    fig, ax = plt.subplots(figsize=(8, 16))
    ax.imshow(regis, cmap=cmap, norm=norm, origin='lower', aspect='auto')
    
    if marsruts:
        mx = [p[1] for p in marsruts]
        my = [p[0] for p in marsruts]
        ax.plot(mx, my, color='#2980b9', linewidth=2.5,
                marker='o', markersize=3)
    
    ax.plot(SAKUMS[1], SAKUMS[0], 'o', markersize=18,
            markerfacecolor='lime', markeredgecolor='black', markeredgewidth=2)
    ax.plot(BEIGAS[1], BEIGAS[0], '*', markersize=22,
            markerfacecolor='red', markeredgecolor='black', markeredgewidth=2)
    
    ax.set_title(
        f'{stat["modelis"]}\n'
        f'Bedru detekcijas: {stat["kopa_bedru_detekcijas"]} | '
        f'Sliktas šūnas: {stat["kopa_sliktu_proc"]}% | '
        f'Izmaksas: {stat["marsruta_izmaksas"]}',
        fontsize=12
    )
    ax.set_xlabel('Joslas platums (šūnas)')
    ax.set_ylabel('Ceļa garums (šūnas)')
    
    legend = [
        Patch(facecolor=KRASAS[1], label=f'Labs ({SVARI["labs"]})'),
        Patch(facecolor=KRASAS[3], label=f'Maza ({SVARI["maza"]})'),
        Patch(facecolor=KRASAS[6], label=f'Izteikta ({SVARI["izteikta"]})'),
        Patch(facecolor=KRASAS[10], label=f'Slikts ({SVARI["slikts"]})'),
        plt.Line2D([0], [0], color='#2980b9', lw=3, label='Maršruts'),
    ]
    ax.legend(handles=legend, loc='center left', bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    plt.savefig(izvades_celš, dpi=110, bbox_inches='tight')
    plt.close(fig)


def vizualizet_salidzinajumu(rezultati: list, izvades_celš: str):
    """Visi modeļi blakus vienā attēlā."""
    derigi = [r for r in rezultati if r is not None]
    if not derigi:
        return
    
    n = len(derigi)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 15), squeeze=False)
    axes = axes[0]
    
    # Vienota krāsu shēma visiem
    visi_svari = sorted(set(KRASAS.keys()))
    krasas = [KRASAS[s] for s in visi_svari]
    cmap = ListedColormap(krasas)
    robezas = [visi_svari[0] - 0.5]
    for i in range(len(visi_svari) - 1):
        robezas.append((visi_svari[i] + visi_svari[i+1]) / 2)
    robezas.append(visi_svari[-1] + 0.5)
    norm = BoundaryNorm(robezas, cmap.N)
    
    for ax, rez in zip(axes, derigi):
        regis = rez['regis']
        marsruts = rez['marsruts']
        stat = rez['statistika']
        
        ax.imshow(regis, cmap=cmap, norm=norm, origin='lower', aspect='auto')
        
        if marsruts:
            mx = [p[1] for p in marsruts]
            my = [p[0] for p in marsruts]
            ax.plot(mx, my, color='#2980b9', linewidth=2,
                    marker='o', markersize=2)
        
        ax.plot(SAKUMS[1], SAKUMS[0], 'o', markersize=15,
                markerfacecolor='lime', markeredgecolor='black', markeredgewidth=2)
        ax.plot(BEIGAS[1], BEIGAS[0], '*', markersize=18,
                markerfacecolor='red', markeredgecolor='black', markeredgewidth=2)
        
        ax.set_title(
            f'{stat["modelis"]}\n'
            f'{stat["kopa_bedru_detekcijas"]} detekcijas | '
            f'{stat["kopa_sliktu_proc"]}% sliktas šūnas\n'
            f'Izmaksas: {stat["marsruta_izmaksas"]}, '
            f'garums: {stat["marsruta_garums"]}',
            fontsize=11
        )
        ax.set_xlabel('Josla')
        ax.set_ylabel('Ceļa garums')
    
    # Kopēja leģenda
    legend = [
        Patch(facecolor=KRASAS[1], label='Labs (1)'),
        Patch(facecolor=KRASAS[3], label='Maza bedre (3)'),
        Patch(facecolor=KRASAS[6], label='Izteikta (6)'),
        Patch(facecolor=KRASAS[10], label='Slikts (10)'),
        plt.Line2D([0], [0], color='#2980b9', lw=3, label='Maršruts'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='lime',
                   markeredgecolor='black', markersize=12, label='Sākums'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
                   markeredgecolor='black', markersize=15, label='Mērķis'),
    ]
    fig.legend(handles=legend, loc='lower center',
               bbox_to_anchor=(0.5, -0.02), ncol=len(legend), fontsize=11)
    
    plt.suptitle(f'YOLO modeļu salīdzinājums ({REGIS_RINDAS}×{REGIS_KOLONNAS} režģis)',
                 fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig(izvades_celš, dpi=110, bbox_inches='tight')
    plt.close(fig)


def vizualizet_statistiku(rezultati: list, izvades_celš: str):
    """Stabiņu diagrammas modeļu salīdzināšanai."""
    derigi = [r for r in rezultati if r is not None]
    if not derigi:
        return
    
    nosaukumi = [r['statistika']['modelis'] for r in derigi]
    bedres = [r['statistika']['kopa_bedru_detekcijas'] for r in derigi]
    izmaksas = [r['statistika']['marsruta_izmaksas'] for r in derigi]
    sliktas_proc = [r['statistika']['kopa_sliktu_proc'] for r in derigi]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    krasas_bars = ['#3498db', '#9b59b6', '#1abc9c', '#e67e22']
    
    axes[0].bar(nosaukumi, bedres, color=krasas_bars[:len(nosaukumi)])
    axes[0].set_title('Detekciju skaits visā video')
    axes[0].set_ylabel('Detekciju skaits')
    for i, v in enumerate(bedres):
        axes[0].text(i, v, str(v), ha='center', va='bottom', fontweight='bold')
    
    axes[1].bar(nosaukumi, sliktas_proc, color=krasas_bars[:len(nosaukumi)])
    axes[1].set_title('Slikto šūnu daļa režģī')
    axes[1].set_ylabel('% no režģa')
    for i, v in enumerate(sliktas_proc):
        axes[1].text(i, v, f'{v}%', ha='center', va='bottom', fontweight='bold')
    
    axes[2].bar(nosaukumi, izmaksas, color=krasas_bars[:len(nosaukumi)])
    axes[2].set_title('A* maršruta izmaksas')
    axes[2].set_ylabel('Kopējās izmaksas')
    for i, v in enumerate(izmaksas):
        axes[2].text(i, v, str(v), ha='center', va='bottom', fontweight='bold')
    
    for ax in axes:
        ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('YOLO modeļu kvantitatīvais salīdzinājums', fontsize=13)
    plt.tight_layout()
    plt.savefig(izvades_celš, dpi=110, bbox_inches='tight')
    plt.close(fig)


def saglabat_piemera_kadrus(rezultati: list, izvades_mape: str):
    """Saglabā vienu piemēra kadru no katra modeļa."""
    for r in rezultati:
        if r is None or r['piemera_kadrs'] is None:
            continue
        kadrs, bedres = r['piemera_kadrs']
        kopija = kadrs.copy()
        h = kopija.shape[0]
        
        # ROI līnijas
        roi_y_sak = int(h * ROI_AUGSAS_LIMIT)
        roi_y_beig = int(h * ROI_APAKSAS_LIMIT)
        cv2.line(kopija, (0, roi_y_sak), (kopija.shape[1], roi_y_sak),
                 (0, 255, 0), 2)
        cv2.line(kopija, (0, roi_y_beig), (kopija.shape[1], roi_y_beig),
                 (0, 255, 0), 2)
        
        # Detekcijas
        for b in bedres:
            krasa = (0, 0, 255) if (roi_y_sak <= b['centrs_y'] <= roi_y_beig) else (128, 128, 128)
            cv2.rectangle(kopija, (b['x1'], b['y1']), (b['x2'], b['y2']), krasa, 2)
        
        # Nosaukums attēlā
        cv2.putText(kopija, r['statistika']['modelis'],
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(kopija, r['statistika']['modelis'],
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 1)
        
        nosaukums = f"piemers_{r['statistika']['modelis']}.png"
        cv2.imwrite(os.path.join(izvades_mape, nosaukums), kopija)


# === 6. CSV/JSON  ===

def saglabat_csv(rezultati: list, izvades_celš: str):
    """CSV ar visu modeļu statistiku — viegli atvērt Excel."""
    derigi = [r['statistika'] for r in rezultati if r is not None]
    if not derigi:
        return
    
    laukumi = list(derigi[0].keys())
    with open(izvades_celš, 'w', newline='', encoding='utf-8') as f:
        rakstītājs = csv.DictWriter(f, fieldnames=laukumi)
        rakstītājs.writeheader()
        for r in derigi:
            rakstītājs.writerow(r)


def saglabat_json(rezultati: list, izvades_celš: str):
    """JSON ar pilnām detaļām."""
    eksports = []
    for r in rezultati:
        if r is None:
            continue
        eksports.append({
            'statistika': r['statistika'],
            'regis': r['regis'].tolist(),
            'marsruts': r['marsruts'] if r['marsruts'] else [],
        })
    with open(izvades_celš, 'w', encoding='utf-8') as f:
        json.dump({
            'svari': SVARI,
            'sliekšņi': LAUKUMA_SLIEKSNI,
            'režģa_izmērs': [REGIS_RINDAS, REGIS_KOLONNAS],
            'sākums': list(SAKUMS),
            'beigas': list(BEIGAS),
            'rezultāti': eksports,
        }, f, indent=2, ensure_ascii=False)


# ===  GALVENĀ DARBPLŪSMA  ===

def main():
    os.makedirs(IZVADES_MAPE, exist_ok=True)
    
    print("=" * 60)
    print("VAIRĀKU YOLO MODEĻU SALĪDZINĀJUMS")
    print("=" * 60)
    print(f"Režģa izmērs:     {REGIS_RINDAS} x {REGIS_KOLONNAS} = "
          f"{REGIS_RINDAS * REGIS_KOLONNAS} šūnas")
    print(f"Kadru intervāls:  katrs {KADRU_INTERVALS}. kadrs")
    print(f"Modeļu skaits:    {len(MODELI)}")
    
    # Apstrādāts katrs modelis
    rezultati = []
    for nosaukums, video in MODELI:
        rez = apstradat_video(nosaukums, video)
        rezultati.append(rez)
    
    derigi = [r for r in rezultati if r is not None]
    if not derigi:
        print("\nNeviens video netika apstrādāts.")
        return
    
    print("\n" + "=" * 60)
    print(f"SAGLABĀJU REZULTĀTUS ({len(derigi)} modeļi)")
    print("=" * 60)
    
    # Individuālas vizualizācijas
    for r in derigi:
        celš = os.path.join(IZVADES_MAPE,
                            f"individ_{r['statistika']['modelis']}.png")
        vizualizet_individualu(r, celš)
        print(f"  Saglabāts: {celš}")
    
    # Salīdzinājuma attēls
    sal_celš = os.path.join(IZVADES_MAPE, "salidzinajums_blakus.png")
    vizualizet_salidzinajumu(rezultati, sal_celš)
    print(f"  Saglabāts: {sal_celš}")
    
    # Statistikas stabiņi
    stat_celš = os.path.join(IZVADES_MAPE, "statistika_stabini.png")
    vizualizet_statistiku(rezultati, stat_celš)
    print(f"  Saglabāts: {stat_celš}")
    
    # Piemēra kadri
    saglabat_piemera_kadrus(rezultati, IZVADES_MAPE)
    print(f"  Saglabāti piemēra kadri")
    
    # CSV un JSON
    csv_celš = os.path.join(IZVADES_MAPE, "rezultati.csv")
    saglabat_csv(rezultati, csv_celš)
    print(f"  Saglabāts: {csv_celš}")
    
    json_celš = os.path.join(IZVADES_MAPE, "rezultati.json")
    saglabat_json(rezultati, json_celš)
    print(f"  Saglabāts: {json_celš}")
    
    # Kopsavilkuma tabula 
    print("\n" + "=" * 60)
    print("KOPSAVILKUMS")
    print("=" * 60)
    print(f"{'Modelis':<15} {'Bedres':>10} {'Sliktas %':>12} {'Izmaksas':>12}")
    print("-" * 60)
    for r in derigi:
        s = r['statistika']
        print(f"{s['modelis']:<15} {s['kopa_bedru_detekcijas']:>10} "
              f"{s['kopa_sliktu_proc']:>11}% {s['marsruta_izmaksas']:>12}")
    
    print(f"\nGATAVS! Visi rezultāti mapē: {IZVADES_MAPE}/")


if __name__ == "__main__":
    main()
