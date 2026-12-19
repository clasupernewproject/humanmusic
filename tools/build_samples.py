import subprocess, numpy as np, os, json, sys
SR = 44100
V = '/home/user/sgossner/vsco-2-ce/'; K = '/home/user/ext/kringel-samples/'; KJ = '/home/user/ext/kajahdus/konsa/'
OUT = '/home/user/humanmusic/samples/'
def load(f, ch=1):
    raw = subprocess.run(['ffmpeg','-v','error','-i',f,'-f','f32le','-ac',str(ch),'-ar',str(SR),'-'],capture_output=True).stdout
    x = np.frombuffer(raw, np.float32).copy()
    return x.reshape(-1, ch) if ch > 1 else x
def enc(x, path, br='96k', ch=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.clip(x, -1, 1).astype(np.float32)
    subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar',str(SR),'-ac',str(ch),'-i','-','-codec:a','libmp3lame','-b:a',br,path], input=x.tobytes(), check=True)
def trim(x, thr=.03):
    a = np.abs(x if x.ndim == 1 else x.max(1)); i = np.argmax(a > thr * a.max())
    return x[max(0, i - int(.004 * SR)):]
def oneshot(x, L, fade=.4, peak=.89):
    x = trim(x)[:int(L * SR)].copy(); n = len(x); f = min(n, int(fade * SR))
    env = np.ones(n); env[n - f:] = np.linspace(1, 0, f) ** 2
    x = x * (env if x.ndim == 1 else env[:, None])
    return x / np.abs(x).max() * peak
def loop(x, start=.6, body=1.6, xf=.3, pad=.1, rms=.2):
    x = trim(x); s = int(start * SR); N = int(body * SR); F = int(xf * SR)
    seg = x[s:s + N + F].copy()                      # N+F campioni
    B = seg[F:F + N].copy()                           # corpo
    w = np.linspace(0, 1, F)
    B[-F:] = seg[F + N - F:F + N] * (1 - w) + seg[:F] * w  # coda che sfuma nell'inizio: periodo esatto N
    B = B / np.sqrt(np.mean(B ** 2)) * rms
    P = int(pad * SR)
    return np.concatenate([B[-P:], B, B[:P]]), P, N
man = {}
def add(group, midi, path): man.setdefault(group, []).append(midi)
# ---- strumenti a colpo singolo (nomi file = nota MIDI reale) ----
mar = {'C2':48,'G2':55,'B2':59,'F3':65,'C4':72,'G4':79,'B4':83,'F5':89,'C6':96}
for n, m in mar.items():
    enc(oneshot(load(f'{V}Percussion/Marimba/Marimba_hit_Outrigger_{n}_loud_01.wav'), 2.6, .8), f'{OUT}marimba/{m}.mp3'); add('marimba', m, '')
glk = {'G4':79,'C5':84,'G5':91,'C6':96}
for n, m in glk.items():
    enc(oneshot(load(f'{V}Percussion/Glock/glock_medium_{n}.wav'), 2.6, 1.2), f'{OUT}glock/{m}.mp3'); add('glock', m, '')
for i in range(10, 36, 2):
    m = 21 + 2 * i
    enc(oneshot(load(f'/home/user/proc/piano/p{i:03d}.wav'), 3.2, 1.2), f'{OUT}piano/{m}.mp3'); add('piano', m, '')
# ---- archi in loop (per glissato e accordi) ----
loops = {}
vln = {'C4':60,'E4':64,'G4':67,'A4':69,'C5':72,'E5':76,'G5':79,'A5':81,'C6':84,'E6':88}
for n, m in vln.items():
    y, P, N = loop(load(f'{V}Strings/Solo Violin/Arco Vib/LLVln_ArcoVib_{n}_p.wav'), start=.8)
    enc(y, f'{OUT}violin/{m}.mp3'); add('violin', m, ''); loops['violin'] = [P / SR, N / SR]
cel = {'C1':36,'E1':40,'G1':43,'B1':47,'D2':50,'F2':53,'A2':57,'C3':60,'E3':64}
for n, m in cel.items():
    y, P, N = loop(load(f'{V}Strings/Cello Section/susvib/susvib_{n}_v1_1.wav'), start=.8)
    enc(y, f'{OUT}cello/{m}.mp3'); add('cello', m, ''); loops['cello'] = [P / SR, N / SR]
vens = {'G2':55,'A2':57,'B2':59,'D3':62,'F#3':66,'A3':69,'C4':72,'E4':76,'G4':79}
for n, m in vens.items():
    y, P, N = loop(load(f'{V}Strings/Violin Section/susVib/VlnEns_susVib_{n}_v1.wav'), start=.8)
    enc(y, f'{OUT}violins/{m}.mp3'); add('violins', m, ''); loops['violins'] = [P / SR, N / SR]
# ---- percussioni ----
dr = {'kick': (K + 'SonicPiAcoustic/bd.flac', 1.2), 'snare': (K + 'SonicPiAcoustic/sd.flac', 1.0), 'hat': (K + 'SonicPiAcoustic/hh.flac', .4),
      'ohat': (K + 'SonicPiAcoustic/oh.flac', 1.2), 'tomlo': (K + 'SonicPiAcoustic/lt.flac', 1.2), 'tomhi': (K + 'SonicPiAcoustic/ht.flac', 1.0),
      'clap': (K + 'KringelPercussion/clap.wav', .8), 'cymbal': (V + 'Percussion/susCymb1-hit_fff_rr1.wav', 4.5),
      'crash': (K + 'SonicPiAcoustic/cr.flac', 3.0), 'bass': (V + 'Percussion/BDrumNewhit_v7_rr1_Sum.wav', 3.5)}
for k, (f, L) in dr.items():
    enc(oneshot(load(f), L, min(1, L * .5)), f'{OUT}drums/{k}.mp3')
# ---- risposta all'impulso: scala del Conservatorio di Helsinki (palloncino), stereo ----
ir = load(KJ + 'KONSA_STAIRS_1.wav', 2)
ir = oneshot(ir, 3.0, 1.2, .9)
enc(ir.reshape(-1), f'{OUT}ir/stairs.mp3', '128k', 2)
man['loops'] = loops
json.dump(man, open('/home/user/proc/manifest.json', 'w'))
print(json.dumps(man))
