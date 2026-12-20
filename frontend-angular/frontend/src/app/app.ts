import { Component, ElementRef, OnDestroy, ViewChild, computed, signal } from '@angular/core';

interface Detection { geste: string; heure: string; }

@Component({
  selector: 'app-root',
  template: `
    <main>
      <h1>Reconnaissance de gestes</h1>

      <div class="statut" [class.ok]="connecte()">
        {{ connecte() ? '● Connecté au serveur' : '○ Déconnecté' }}
      </div>

      <div class="cadre">
        <video #video autoplay playsinline muted></video>
        @if (actif() && progression() < 1) {
          <div class="chargement">Initialisation… {{ pourcent(progression()) }}%</div>
        }
      </div>
      <div class="diag">
        mains : <b [class.bon]="mains()">{{ mains() ? 'détectées' : 'non vues' }}</b>
        · {{ fps() }} images/s traitées · {{ ms() }} ms par image
      </div>
      <label class="vue">
        <input type="checkbox" (change)="basculerVue($any($event.target).checked)"> Voir ce que voit le serveur
      </label>
      @if (vueUrl()) { <img class="vue-img" [src]="vueUrl()" alt="Vue du serveur"> }
      <canvas #canvas width="640" height="480" hidden></canvas>

      @if (erreur()) { <p class="erreur">{{ erreur() }}</p> }

      <div class="resultat" [class.actif]="geste()">
        {{ geste() ? geste()!.toUpperCase() : 'En attente d\\'un geste…' }}
      </div>

      <section class="barres">
        @for (l of lignes(); track l[0]) {
          <div class="ligne">
            <span>{{ l[0] }}</span>
            <div class="barre"><div class="rempli" [style.width.%]="pourcent(l[1])"></div></div>
            <span class="pct">{{ pourcent(l[1]) }}%</span>
          </div>
        }
      </section>

      <div class="boutons">
        <button (click)="demarrer()" [disabled]="actif()">Démarrer</button>
        <button (click)="arreter()" [disabled]="!actif()">Arrêter</button>
        <button (click)="historique.set([])" [disabled]="historique().length === 0">Effacer l'historique</button>
      </div>

      <section class="historique">
        <h2>Historique</h2>
        @if (historique().length === 0) {
          <p class="vide">Aucun geste reconnu pour l'instant.</p>
        }
        <div class="phrase">{{ phrase() }}</div>
        <ul>
          @for (d of historique(); track $index) {
            <li><strong>{{ d.geste }}</strong> <small>{{ d.heure }}</small></li>
          }
        </ul>
      </section>
    </main>
  `,
  styles: [`
    main { max-width: 680px; margin: 1.5rem auto; padding: 0 1rem; text-align: center; font-family: system-ui, sans-serif; }
    .statut { font-size: .9rem; color: #b71c1c; margin-bottom: .5rem; }
    .statut.ok { color: #2e7d32; }
    .cadre { position: relative; }
    video { width: 100%; border-radius: 12px; transform: scaleX(-1); background: #111; display: block; }
    .chargement { position: absolute; inset: auto 0 12px 0; color: #fff; text-shadow: 0 0 4px #000; }
    .erreur { color: #b71c1c; }
    .vue { display: block; margin: .5rem 0; font-size: .85rem; }
    .vue-img { width: 100%; border-radius: 12px; }
    .diag { margin-top: .5rem; font-size: .85rem; color: #555; }
    .diag .bon { color: #2e7d32; }
    .diag b { color: #b71c1c; }
    .resultat { margin: 1rem 0; padding: 1rem; font-size: 2rem; border-radius: 12px; background: #eee; color: #444; transition: background .2s; }
    .resultat.actif { background: #2e7d32; color: #fff; }
    .ligne { display: flex; align-items: center; gap: .6rem; margin: .3rem 0; }
    .ligne span:first-child { width: 80px; text-align: right; }
    .pct { width: 45px; text-align: left; }
    .barre { flex: 1; height: 14px; background: #e0e0e0; border-radius: 7px; overflow: hidden; }
    .rempli { height: 100%; background: #1976d2; transition: width .15s; }
    .boutons { margin: 1rem 0; display: flex; gap: .5rem; justify-content: center; flex-wrap: wrap; }
    button { padding: .6rem 1.2rem; border-radius: 8px; border: 1px solid #999; cursor: pointer; }
    button:disabled { opacity: .5; cursor: default; }
    .historique { text-align: left; border-top: 1px solid #ddd; padding-top: .5rem; }
    .phrase { font-size: 1.3rem; margin-bottom: .5rem; }
    ul { padding-left: 1.2rem; max-height: 180px; overflow-y: auto; }
    .vide { color: #888; }
  `]
})
export class App implements OnDestroy {
  @ViewChild('video') video!: ElementRef<HTMLVideoElement>;
  @ViewChild('canvas') canvas!: ElementRef<HTMLCanvasElement>;

  readonly urlWs = 'ws://localhost:8000/ws';
  readonly confirmations = 3;   // détections consécutives nécessaires pour valider un geste

  connecte = signal(false);
  actif = signal(false);
  erreur = signal('');
  progression = signal(0);
  probas = signal<Record<string, number>>({});
  geste = signal<string | null>(null);
  mains = signal(false);
  fps = signal(0);
  ms = signal(0);
  vueUrl = signal('');
  historique = signal<Detection[]>([]);

  lignes = computed(() => Object.entries(this.probas()).sort((a, b) => b[1] - a[1]));
  phrase = computed(() => this.historique().map(d => d.geste).reverse().join(' '));

  private ws?: WebSocket;
  private timer?: ReturnType<typeof setInterval>;
  private stream?: MediaStream;
  private candidat: string | null = null;
  private compteur = 0;
  private dernier: string | null = null;
  private timerVue?: ReturnType<typeof setInterval>;
  private enVol = false;        // une seule image en attente de réponse : pas de file d'attente
  private dernierEnvoi = 0;

  pourcent(v: number) { return Math.round(v * 100); }

  async demarrer() {
    this.erreur.set('');
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    } catch {
      this.erreur.set('Impossible d\'accéder à la webcam (permission refusée ou caméra utilisée ailleurs).');
      return;
    }
    this.video.nativeElement.srcObject = this.stream;

    this.ws = new WebSocket(this.urlWs);
    this.ws.onopen = () => this.connecte.set(true);
    this.ws.onclose = () => { this.connecte.set(false); if (this.actif()) this.erreur.set('Connexion au serveur perdue.'); };
    this.ws.onerror = () => this.erreur.set('Serveur injoignable. Vérifiez que uvicorn tourne sur le port 8000.');
    this.ws.onmessage = (e) => { this.enVol = false; this.traiter(JSON.parse(e.data)); };

    this.actif.set(true);
    this.timer = setInterval(() => this.envoyerImage(), 20);
  }

  private traiter(d: { geste: string | null; probas: Record<string, number>; progression: number; mains: boolean; fps: number; ms: number }) {
    this.progression.set(d.progression);
    this.mains.set(d.mains);
    this.fps.set(d.fps);
    this.ms.set(d.ms);
    this.probas.set(d.probas);

    // anti-clignotement : le même résultat doit se répéter N fois
    if (d.geste === this.candidat) this.compteur++;
    else { this.candidat = d.geste; this.compteur = 1; }

    if (this.compteur >= this.confirmations) {
      this.geste.set(d.geste);
      if (d.geste === null) this.dernier = null;               // retour au repos : on peut re-détecter
      else if (d.geste !== this.dernier) {                     // nouveau geste : on l'ajoute une seule fois
        this.dernier = d.geste;
        const heure = new Date().toLocaleTimeString('fr-FR');
        this.historique.update(h => [{ geste: d.geste!, heure }, ...h]);
      }
    }
  }

  private envoyerImage() {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    const maintenant = performance.now();
    if (this.enVol && maintenant - this.dernierEnvoi > 2000) this.enVol = false;   // réponse perdue : on repart
    if (this.enVol || maintenant - this.dernierEnvoi < 60) return;                // max ~15 images/s
    this.enVol = true;
    this.dernierEnvoi = maintenant;

    const c = this.canvas.nativeElement;
    const ctx = c.getContext('2d')!;
    ctx.save();
    ctx.translate(c.width, 0);
    ctx.scale(-1, 1);                    // miroir, comme cv2.flip pendant la collecte
    const v = this.video.nativeElement;
    if (!v.videoWidth || !v.videoHeight) { ctx.restore(); this.enVol = false; return; }   // caméra pas prête
    // recadrage centré au format du canvas (4:3), SANS déformer l'image
    const ratio = c.width / c.height;
    let sw = v.videoWidth, sh = v.videoHeight, sx = 0, sy = 0;
    if (sw / sh > ratio) { sw = sh * ratio; sx = (v.videoWidth - sw) / 2; }
    else { sh = sw / ratio; sy = (v.videoHeight - sh) / 2; }
    ctx.drawImage(v, sx, sy, sw, sh, 0, 0, c.width, c.height);
    ctx.restore();
    const t = maintenant / 1000;         // horodatage de la capture (secondes)
    c.toBlob(async (b) => {
      if (!b || this.ws?.readyState !== WebSocket.OPEN) { this.enVol = false; return; }
      const jpeg = new Uint8Array(await b.arrayBuffer());
      const msg = new Uint8Array(8 + jpeg.length);
      new DataView(msg.buffer).setFloat64(0, t);   // 8 octets, big-endian
      msg.set(jpeg, 8);
      this.ws.send(msg);
    }, 'image/jpeg', 0.8);
  }

  basculerVue(actif: boolean) {
    clearInterval(this.timerVue);
    if (!actif) { this.vueUrl.set(''); return; }
    this.vueUrl.set(`http://localhost:8000/vue?t=${Date.now()}`);
    this.timerVue = setInterval(() => this.vueUrl.set(`http://localhost:8000/vue?t=${Date.now()}`), 1000);
  }

  arreter() {
    this.actif.set(false);
    clearInterval(this.timer);
    this.ws?.close();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.geste.set(null);
    this.enVol = false;
    this.probas.set({});
    this.progression.set(0);
    this.candidat = null; this.compteur = 0; this.dernier = null;
  }

  ngOnDestroy() { this.arreter(); clearInterval(this.timerVue); }
}
