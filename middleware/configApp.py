"""
Flask single-file app — Interfaz mejorada para generar .env + config.json
Run: python fl_middleware_config_app.py
Open: http://localhost:5001
Dependencies: pip install Flask
"""

from flask import Flask, request, render_template_string, send_file, flash
import io, zipfile, json, os
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'dev-secret-key'
GENERATED_DIR = 'generated_configs'
os.makedirs(GENERATED_DIR, exist_ok=True)

TEMPLATE = '''
<!doctype html>
<html lang="es">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>Generador configuración — Middleware FL</title>
    <style>
      :root{
        --bg:#f4f6fb;
        --card:#ffffff;
        --muted:#6b7280;
        --accent:#2563eb;
        --accent-600:#1e40af;
        --radius:10px;
        --gap:14px;
        --maxw:980px;
      }
      *{box-sizing:border-box}
      body{font-family:Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial; background:var(--bg); margin:0; padding:28px; color:#0f172a}
      .wrap{max-width:var(--maxw); margin:0 auto}
      header{display:flex;align-items:center;gap:16px;margin-bottom:18px}
      h1{font-size:20px;margin:0}
      .sub{color:var(--muted); font-size:13px}

      /* grid layout */
      .grid{display:grid;grid-template-columns: 1fr 360px; gap:var(--gap)}
      @media (max-width:1000px){ .grid{grid-template-columns: 1fr} }

      .card{background:var(--card); border-radius:var(--radius); padding:16px; box-shadow:0 6px 18px rgba(16,24,40,0.06)}
      .card.h{display:flex;align-items:center;justify-content:space-between;gap:12px}
      .group{display:grid;grid-template-columns: repeat(2,1fr); gap:12px}
      .row{display:flex;gap:12px;align-items:center}
      label{font-weight:600; font-size:13px; color:#0f172a}
      .muted{color:var(--muted); font-size:13px}
      input[type="text"], input[type="number"], select, textarea{
        width:100%; padding:9px 10px; border-radius:8px; border:1px solid #e6e9f2; font-size:14px;
        background:linear-gradient(#fff,#fbfdff);
      }
      textarea{min-height:88px; resize:vertical}
      .field{display:flex;flex-direction:column; gap:6px; margin-bottom:6px}
      .full{grid-column: 1 / -1}
      .small{font-size:12px;color:var(--muted)}
      .btn{
        background:var(--accent); color:white; border:0; padding:10px 14px; border-radius:10px; font-weight:700; cursor:pointer;
        box-shadow: 0 6px 18px rgba(37,99,235,0.15);
      }
      .btn.secondary{background:transparent;color:var(--accent-600);border:1px solid rgba(37,99,235,0.12)}
      .controls{display:flex;gap:10px;align-items:center; margin-top:12px}

      /* switch */
      .switch{position:relative;width:44px;height:26px;background:#e6e9f2;border-radius:999px; cursor:pointer; transition:.18s}
      .switch .dot{position:absolute;top:3px;left:3px;width:20px;height:20px;background:white;border-radius:50%;box-shadow:0 2px 8px rgba(2,6,23,0.08); transition:.18s}
      .switch.on{background:linear-gradient(90deg,var(--accent),var(--accent-600))}
      .switch.on .dot{left:21px}

      /* sidebar preview */
      .preview-title{display:flex;justify-content:space-between;align-items:center;gap:8px}
      pre{background:#0b1220;color:#e6eef7;padding:12px;border-radius:8px;overflow:auto;font-size:13px}
      .muted-note{font-size:12px;color:#475569}

      footer{margin-top:14px;color:var(--muted);font-size:13px}
      .hint{font-size:12px;color:#475569;margin-top:8px}

      /* compact input sizes for specific fields */
      .compact{max-width:140px}
      .compact-full{max-width:220px}

      /* help tooltip */
      .help{font-size:12px;color:var(--muted); margin-left:6px}

      /* inline button next to input */
      .inline-row{display:flex;gap:8px;align-items:center}
      .btn.small{padding:6px 10px;border-radius:8px;font-size:13px;box-shadow:none}
    </style>
  </head>
  <body>
    <div class="wrap">
      <header>
        <div>
          <h1>Generador de configuración — Middleware FL</h1>
          <div class="sub">Rellena las opciones y genera <strong>.env</strong> y <strong>config.json</strong></div>
        </div>
      </header>

      {% with messages = get_flashed_messages() %}
        {% if messages %}
          <div class="card" style="margin-bottom:12px;"><strong>{{ messages[0] }}</strong></div>
        {% endif %}
      {% endwith %}

      <div class="grid">
        <!-- main form -->
        <div>
          <form method="post" action="/generate" id="cfgForm">
            <div class="card">
              <div class="group">
                <div class="field full">
                  <label>Clave de cifrado (base64) <span class="small">KEY</span></label>
                  <div class="inline-row">
                    <input name="KEY" id="KEY" value="{{ defaults.KEY }}" required>
                    <!-- botón para generar key -->
                    <button type="button" class="btn small secondary" onclick="generateKey()" title="Generar clave aleatoria">Generar</button>
                  </div>
                  <div class="hint">Base64 — usada para cifrado/firmas según tu middleware. (Generada: 32 bytes → base64)</div>
                </div>

                <div class="field">
                  <label>IDs de cliente <span class="small">CLIENT_IDS</span></label>
                  <input name="CLIENT_IDS" id="CLIENT_IDS" value="{{ defaults.CLIENT_IDS }}">
                  <div class="small">Separados por coma: <code>client_1,client_2</code></div>
                </div>

                <div class="field">
                  <label>Número de épocas <span class="small">EPOCHS</span></label>
                  <input type="number" name="EPOCHS" min="1" id="EPOCHS" value="{{ defaults.EPOCHS }}" class="compact">
                </div>

                <div class="field">
                  <label>Puerto <span class="small">PORT</span></label>
                  <input type="number" name="PORT" min="1" id="PORT" value="{{ defaults.PORT }}" class="compact">
                </div>

                <div class="field full">
                  <label>Contraseñas por cliente <span class="small">CLIENT_X_PWD</span></label>
                  <textarea name="CLIENT_PWDS" id="CLIENT_PWDS">{{ defaults.CLIENT_PWDS }}</textarea>
                  <div class="small">Formato por línea: <code>CLIENT_1_PWD=password1</code></div>
                </div>

                <div class="field">
                  <label>Rango de clases <span class="small">CLIENT_RANGES</span></label>
                  <input name="CLIENT_RANGES" id="CLIENT_RANGES" value="{{ defaults.CLIENT_RANGES }}">
                </div>

                <div class="field">
                  <label>Modelo <span class="small">MODEL_TYPE</span></label>
                  <select name="MODEL_TYPE" id="MODEL_TYPE" class="compact-full">
                    <option value="mnist" {% if defaults.MODEL_TYPE=='mnist' %}selected{% endif %}>mnist</option>
                    <option value="clinical" {% if defaults.MODEL_TYPE=='clinical' %}selected{% endif %}>clinical</option>
                  </select>
                </div>

                <div class="field full">
                  <label>Dirección del servidor de agregación <span class="small">SERVER_ADDRESS</span></label>
                  <input name="SERVER_ADDRESS" id="SERVER_ADDRESS" value="{{ defaults.SERVER_ADDRESS }}">
                </div>

                <div class="field">
                  <label>EXPECTED_CLIENTS</label>
                  <input type="number" name="EXPECTED_CLIENTS" id="EXPECTED_CLIENTS" value="{{ defaults.EXPECTED_CLIENTS }}" class="compact">
                </div>

                <div class="field">
                  <label>ROUND_TIMEOUT (s)</label>
                  <input type="number" name="ROUND_TIMEOUT" id="ROUND_TIMEOUT" value="{{ defaults.ROUND_TIMEOUT }}" class="compact">
                </div>

                <div class="field">
                  <label>Agregación <span class="small">AGG_TYPE</span></label>
                  <select name="AGG_TYPE" id="AGG_TYPE" class="compact-full">
                    <option value="SimpleAvgAggregator" {% if defaults.AGG_TYPE=='SimpleAvgAggregator' %}selected{% endif %}>SimpleAvg</option>
                    <option value="WeightedAvg" {% if defaults.AGG_TYPE=='WeightedAvg' %}selected{% endif %}>WeightedAvg</option>
                  </select>
                </div>

                <div class="field">
                  <label>NUM_SAMPLES</label>
                  <input type="number" name="NUM_SAMPLES" id="NUM_SAMPLES" value="{{ defaults.NUM_SAMPLES }}" class="compact">
                </div>

                <div class="field">
                  <label>NUM_ROUNDS</label>
                  <input type="number" name="NUM_ROUNDS" id="NUM_ROUNDS" value="{{ defaults.NUM_ROUNDS }}" class="compact">
                </div>
              </div>
            </div>

            <!-- DP card -->
            <div class="card" style="margin-top:12px;">
              <div class="card h">
                <div>
                  <strong>Privacidad diferencial</strong>
                  <div class="small">Activa añadir ruido y parámetros DP</div>
                </div>
                <div class="row">
                  <div id="dpSwitch" class="switch {% if defaults.USE_DP %}on{% endif %}" onclick="toggleSwitch(this)">
                    <div class="dot"></div>
                  </div>
                </div>
              </div>

              <div id="dpOptions" style="margin-top:12px; {% if not defaults.USE_DP %}display:none{% endif %}">
                <div class="row" style="gap:10px">
                  <div style="flex:1">
                    <label>Mecanismo</label>
                    <select name="DP_MECHANISM" id="DP_MECHANISM">
                      <option value="gaussian" {% if defaults.DP_MECHANISM=='gaussian' %}selected{% endif %}>gaussian</option>
                      <option value="laplace" {% if defaults.DP_MECHANISM=='laplace' %}selected{% endif %}>laplace</option>
                      <option value="none" {% if defaults.DP_MECHANISM=='none' %}selected{% endif %}>none</option>
                    </select>
                  </div>
                  <div style="width:120px">
                    <label>ε</label>
                    <input name="DP_EPSILON" id="DP_EPSILON" value="{{ defaults.DP_EPSILON }}">
                  </div>
                  <div style="width:120px">
                    <label>δ</label>
                    <input name="DP_DELTA" id="DP_DELTA" value="{{ defaults.DP_DELTA }}">
                  </div>
                </div>

                <div class="field" style="margin-top:10px">
                  <label>DP_CLIP_NORM</label>
                  <input name="DP_CLIP_NORM" id="DP_CLIP_NORM" value="{{ defaults.DP_CLIP_NORM }}">
                  <div class="small">Norma de recorte por muestra (float)</div>
                </div>
              </div>
            </div>

            <!-- Encryption card -->
            <div class="card" style="margin-top:12px;">
              <strong>Cifrado</strong>
              <div class="small">Elige modo de encriptación que usará el middleware</div>

              <div style="margin-top:10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap">
                <select name="ENCRYPTION_MODE" id="ENCRYPTION_MODE" style="min-width:160px">
                  <option value="dp" {% if defaults.ENCRYPTION_MODE=='dp' %}selected{% endif %}>dp</option>
                  <option value="simple" {% if defaults.ENCRYPTION_MODE=='simple' %}selected{% endif %}>simple</option>
                  <option value="homomorphic" {% if defaults.ENCRYPTION_MODE=='homomorphic' %}selected{% endif %}>homomorphic</option>
                </select>

                <label style="display:flex;align-items:center;gap:8px;margin-left:auto">
                  <input type="checkbox" name="SAVE_ON_SERVER" id="SAVE_ON_SERVER">
                  <span class="small">Guardar ficheros en servidor</span>
                </label>
              </div>
            </div>

            <div style="display:flex;gap:10px;margin-top:12px">
              <button type="button" class="btn" onclick="previewConfig()">Previsualizar</button>
              <button type="submit" class="btn">Generar y descargar ZIP</button>
              <button type="button" class="btn secondary" onclick="fillDefaults()">Restablecer valores</button>
            </div>

            <div class="hint">Si marcas "Guardar ficheros en servidor" se almacenarán en <code>{{ gen_dir }}</code> con timestamp.</div>
          </form>
        </div>

        <!-- sidebar: preview -->
        <aside>
          <div class="card">
            <div class="preview-title">
              <div>
                <strong>Preview rápido</strong>
                <div class="small">Muestra .env y config.json</div>
              </div>
              <div class="small muted-note">Generado: {{ now }}</div>
            </div>

            <div style="margin-top:12px">
              <div style="display:flex;gap:8px;margin-bottom:8px">
                <button class="btn secondary" onclick="previewEnv()">.env</button>
                <button class="btn secondary" onclick="previewJson()">config.json</button>
              </div>

              <div id="previewArea">
                <pre id="previewText">Pulsa "Previsualizar" o los botones .env / config.json para ver el contenido aquí.</pre>
              </div>
            </div>

          </div>

          <div class="card" style="margin-top:12px">
            <div><strong>Ayuda rápida</strong></div>
            <div class="muted-note" style="margin-top:8px">
              • CLIENT_IDS y CLIENT_RANGES deben respetar el mismo orden.<br>
              • CLIENT_PWDS: una línea por cliente, en mayúsculas para la clave (ej. CLIENT_1_PWD=...).<br>
              • DP: activa solo si quieres añadir ruido diferencial. <br>
              • Homomorphic: requiere librerías externas si quieres usarlo en producción.
            </div>
          </div>
        </aside>
      </div>

      <footer>
        <div class="muted">Archivos guardados en servidor (si eliges guardar): <code>{{ gen_dir }}</code></div>
      </footer>
    </div>

    <script>
      // Toggle DP switch visuals + hidden input management
      function toggleSwitch(el){
        el.classList.toggle('on');
        const on = el.classList.contains('on');
        const dpOptions = document.getElementById('dpOptions');
        dpOptions.style.display = on ? 'block' : 'none';

        // Add/remove hidden form input 'USE_DP' to mark checked state
        let existing = document.querySelector('input[name="USE_DP"]');
        if(on){
          if(!existing){
            let inp = document.createElement('input');
            inp.type = 'hidden'; inp.name = 'USE_DP'; inp.value = 'true';
            inp.id = 'use_dp_hidden';
            document.getElementById('cfgForm').appendChild(inp);
          }
        } else {
          if(existing){ existing.remove(); }
          let hid = document.getElementById('use_dp_hidden');
          if(hid) hid.remove();
        }
      }

      // Initialize hidden input if page loaded with DP on
      (function(){
        const dpSwitch = document.getElementById('dpSwitch');
        if(dpSwitch && dpSwitch.classList.contains('on')){
          let inp = document.createElement('input'); inp.type='hidden'; inp.name='USE_DP'; inp.value='true'; inp.id='use_dp_hidden';
          document.getElementById('cfgForm').appendChild(inp);
        }
      })();

      // Build .env text from current form values
      function buildEnvText(){
        const form = document.getElementById('cfgForm');
        const data = new FormData(form);
        const keys = [
          'KEY','CLIENT_IDS','EPOCHS','CLIENT_RANGES','MODEL_TYPE','SERVER_ADDRESS','PORT',
          'EXPECTED_CLIENTS','ROUND_TIMEOUT','AGG_TYPE','NUM_SAMPLES','NUM_ROUNDS','ENCRYPTION_MODE'
        ];
        let lines = [];
        keys.forEach(k => {
          lines.push(`${k}=${(data.get(k)||'').toString()}`);
        });

        // client pwds
        const pwds = (data.get('CLIENT_PWDS')||'').toString().trim();
        if(pwds){
          pwds.split('\\n').forEach(l => { if(l.trim()) lines.push(l.trim().toUpperCase()); });
        }

        // DP
        const use_dp = data.get('USE_DP') !== null;
        lines.push(`USE_DP=${use_dp}`);
        if(use_dp){
          lines.push(`DP_MECHANISM=${data.get('DP_MECHANISM')||''}`);
          lines.push(`DP_EPSILON=${data.get('DP_EPSILON')||''}`);
          lines.push(`DP_DELTA=${data.get('DP_DELTA')||''}`);
          lines.push(`DP_CLIP_NORM=${data.get('DP_CLIP_NORM')||''}`);
        }
        return lines.join('\\n') + '\\n';
      }

      // Build config.json object
      function buildJsonConfig(){
        const form = document.getElementById('cfgForm');
        const data = new FormData(form);
        const cfg = {};
        cfg.KEY = data.get('KEY')||'';
        cfg.CLIENT_IDS = (data.get('CLIENT_IDS')||'').split(',').map(s=>s.trim()).filter(Boolean);
        cfg.EPOCHS = Number(data.get('EPOCHS')||0);
        cfg.CLIENT_RANGES = (data.get('CLIENT_RANGES')||'').split(',').map(s=>s.trim()).filter(Boolean);
        cfg.MODEL_TYPE = data.get('MODEL_TYPE')||'';
        cfg.SERVER_ADDRESS = data.get('SERVER_ADDRESS')||'';
        cfg.PORT = Number(data.get('PORT')||0);
        cfg.EXPECTED_CLIENTS = Number(data.get('EXPECTED_CLIENTS')||0);
        cfg.ROUND_TIMEOUT = Number(data.get('ROUND_TIMEOUT')||0);
        cfg.AGG_TYPE = data.get('AGG_TYPE')||'';
        cfg.NUM_SAMPLES = Number(data.get('NUM_SAMPLES')||0);
        cfg.NUM_ROUNDS = Number(data.get('NUM_ROUNDS')||0);
        cfg.ENCRYPTION_MODE = data.get('ENCRYPTION_MODE')||'';
        cfg.USE_DP = data.get('USE_DP') !== null;
        if(cfg.USE_DP){
          cfg.DP_MECHANISM = data.get('DP_MECHANISM')||'';
          cfg.DP_EPSILON = parseFloat(data.get('DP_EPSILON')||0) || data.get('DP_EPSILON');
          const d = data.get('DP_DELTA'); cfg.DP_DELTA = d ? parseFloat(d) || d : d;
          cfg.DP_CLIP_NORM = parseFloat(data.get('DP_CLIP_NORM')||0) || data.get('DP_CLIP_NORM');
        }
        // client pwds
        const pw = (data.get('CLIENT_PWDS')||'').toString().trim();
        if(pw){
          cfg.CLIENT_PWDS = {};
          pw.split('\\n').forEach(l=>{
            const ln = l.trim();
            if(!ln) return;
            if(ln.includes('=')){
              const parts = ln.split('=');
              const k = parts[0].trim();
              const v = parts.slice(1).join('=').trim();
              cfg.CLIENT_PWDS[k] = v;
            }
          });
        }
        return cfg;
      }

      // preview handlers
      function previewEnv(){
        document.getElementById('previewText').textContent = buildEnvText();
      }
      function previewJson(){
        document.getElementById('previewText').textContent = JSON.stringify(buildJsonConfig(), null, 2);
      }
      function previewConfig(){
        // show both: env then json
        const env = buildEnvText();
        const jsn = JSON.stringify(buildJsonConfig(), null, 2);
        document.getElementById('previewText').textContent = env + '\\n/* config.json */\\n' + jsn;
      }

      // restore defaults (client-side)
      function fillDefaults(){
        if(!confirm('¿Restaurar valores por defecto?')) return;
        const defaults = {{ defaults | tojson }};
        for(let k in defaults){
          const el = document.getElementById(k);
          if(el) el.value = defaults[k];
        }
        // CLIENT_PWDS field specially
        const cp = document.getElementById('CLIENT_PWDS');
        if(cp) cp.value = defaults.CLIENT_PWDS;
        // DP switch
        const dpSw = document.getElementById('dpSwitch');
        if(defaults.USE_DP){
          if(!dpSw.classList.contains('on')) toggleSwitch(dpSw);
        } else {
          if(dpSw.classList.contains('on')) toggleSwitch(dpSw);
        }
      }

      // --------- NUEVA FUNCIÓN: generar clave aleatoria en base64 ----------
      // Genera 32 bytes aleatorios (256 bits) y los codifica en base64.
      // Si 64 bytes (512 bits) cambiar 32 por 64 en crypto.getRandomValues(...)
      function generateKey(byteLen = 32){
        try {
          // usar crypto del navegador
          const arr = new Uint8Array(byteLen);
          window.crypto.getRandomValues(arr);

          // convertir a cadena binaria y luego a base64
          // para evitar problemas de apply con arrays grandes, convertimos manualmente
          let bin = '';
          for (let i = 0; i < arr.length; i++) {
            bin += String.fromCharCode(arr[i]);
          }
          const b64 = btoa(bin);
          const input = document.getElementById('KEY');
          if(input){
            input.value = b64;
            // opcional: actualizar preview automáticamente si está visible
            const preview = document.getElementById('previewText');
            if(preview && preview.textContent && preview.textContent.includes('KEY=')){
              // actualizamos el preview si estaba mostrando .env
              // simple: si el preview contiene "KEY=" usamos previewEnv()
              previewEnv();
            }
          }
        } catch (e) {
          alert('Error generando clave: ' + e);
        }
      }
      // ------------------------------------------------------------------

    </script>
  </body>
</html>
'''

DEFAULTS = {
    'KEY': 'PazTuDyiUglZLSfEbFGuE7NMrVAVG8k3SdJe1scpqW4=',
    'CLIENT_IDS': 'client_1,client_2',
    'EPOCHS': '10',
    'PORT': '5001',
    'CLIENT_PWDS': 'CLIENT_1_PWD=password1\nCLIENT_2_PWD=password1',
    'CLIENT_RANGES': '0-4,5-9',
    'MODEL_TYPE': 'mnist',
    'SERVER_ADDRESS': 'https://localhost:5001',
    'EXPECTED_CLIENTS': '2',
    'ROUND_TIMEOUT': '30',
    'AGG_TYPE': 'SimpleAvgAggregator',
    'NUM_SAMPLES': '10000',
    'NUM_ROUNDS': '10',
    'USE_DP': True,
    'DP_MECHANISM': 'gaussian',
    'DP_EPSILON': '200.0',
    'DP_DELTA': '1e-5',
    'DP_CLIP_NORM': '2.0',
    'ENCRYPTION_MODE': 'homomorphic'
}

def build_env_from_form(form):
    lines = []
    keys = [
        'KEY','CLIENT_IDS','EPOCHS','CLIENT_RANGES','MODEL_TYPE','SERVER_ADDRESS','PORT',
        'EXPECTED_CLIENTS','ROUND_TIMEOUT','AGG_TYPE','NUM_SAMPLES','NUM_ROUNDS','ENCRYPTION_MODE'
    ]
    for k in keys:
        v = form.get(k, '')
        lines.append(f"{k}={v}")

    client_pwds = form.get('CLIENT_PWDS','').strip()
    if client_pwds:
        for ln in client_pwds.splitlines():
            ln = ln.strip()
            if not ln: continue
            if '=' in ln:
                key, val = ln.split('=',1)
                key = key.strip().upper()
                val = val.strip()
                lines.append(f"{key}={val}")
            else:
                lines.append(ln)

    use_dp = 'USE_DP' in form
    lines.append(f"USE_DP={str(use_dp)}")
    if use_dp:
        lines.append(f"DP_MECHANISM={form.get('DP_MECHANISM','')}")
        lines.append(f"DP_EPSILON={form.get('DP_EPSILON','')}")
        lines.append(f"DP_DELTA={form.get('DP_DELTA','')}")
        lines.append(f"DP_CLIP_NORM={form.get('DP_CLIP_NORM','')}")
    return '\n'.join(lines) + '\n'

def build_json_from_form(form):
    cfg = {}
    def get(k, default=''):
        return form.get(k, default)

    cfg['KEY'] = get('KEY')
    cfg['CLIENT_IDS'] = [s.strip() for s in get('CLIENT_IDS','').split(',') if s.strip()]
    try:
        cfg['EPOCHS'] = int(get('EPOCHS','0'))
    except:
        cfg['EPOCHS'] = get('EPOCHS','0')
    cfg['CLIENT_RANGES'] = [r.strip() for r in get('CLIENT_RANGES','').split(',') if r.strip()]
    cfg['MODEL_TYPE'] = get('MODEL_TYPE')
    cfg['SERVER_ADDRESS'] = get('SERVER_ADDRESS')
    cfg['PORT'] = int(get('PORT','0')) if get('PORT','').isdigit() else get('PORT')
    cfg['EXPECTED_CLIENTS'] = int(get('EXPECTED_CLIENTS','0')) if get('EXPECTED_CLIENTS','').isdigit() else get('EXPECTED_CLIENTS')
    cfg['ROUND_TIMEOUT'] = int(get('ROUND_TIMEOUT','0')) if get('ROUND_TIMEOUT','').isdigit() else get('ROUND_TIMEOUT')
    cfg['AGG_TYPE'] = get('AGG_TYPE')
    cfg['NUM_SAMPLES'] = int(get('NUM_SAMPLES','0')) if get('NUM_SAMPLES','').isdigit() else get('NUM_SAMPLES')
    cfg['NUM_ROUNDS'] = int(get('NUM_ROUNDS','0')) if get('NUM_ROUNDS','').isdigit() else get('NUM_ROUNDS')
    cfg['ENCRYPTION_MODE'] = get('ENCRYPTION_MODE')

    cfg['USE_DP'] = 'USE_DP' in form
    if cfg['USE_DP']:
        cfg['DP_MECHANISM'] = get('DP_MECHANISM')
        cfg['DP_EPSILON'] = float(get('DP_EPSILON','0')) if get('DP_EPSILON','').replace('.','',1).isdigit() else get('DP_EPSILON')
        try:
            cfg['DP_DELTA'] = float(get('DP_DELTA','0'))
        except:
            cfg['DP_DELTA'] = get('DP_DELTA')
        try:
            cfg['DP_CLIP_NORM'] = float(get('DP_CLIP_NORM','0'))
        except:
            cfg['DP_CLIP_NORM'] = get('DP_CLIP_NORM')

    pwds = {}
    for ln in get('CLIENT_PWDS','').splitlines():
        ln = ln.strip()
        if not ln: continue
        if '=' in ln:
            k,v = ln.split('=',1)
            pwds[k.strip()] = v.strip()
    if pwds:
        cfg['CLIENT_PWDS'] = pwds

    return cfg

@app.route('/', methods=['GET'])
def index():
    now = datetime.utcnow().isoformat() + 'Z'
    return render_template_string(TEMPLATE, defaults=DEFAULTS, now=now, gen_dir=GENERATED_DIR)

@app.route('/generate', methods=['POST'])
def generate():
    form = request.form
    env_text = build_env_from_form(form)
    cfg_json = build_json_from_form(form)

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('.env', env_text)
        zf.writestr('config.json', json.dumps(cfg_json, indent=2))
    zip_buffer.seek(0)

    if 'SAVE_ON_SERVER' in request.form:
        timestamp = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
        base_path = os.path.join(GENERATED_DIR, f'config_{timestamp}')
        os.makedirs(base_path, exist_ok=True)
        with open(os.path.join(base_path, '.env'), 'w', encoding='utf-8') as f:
            f.write(env_text)
        with open(os.path.join(base_path, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(cfg_json, f, indent=2)
        flash(f'Ficheros guardados en {base_path}')

    return send_file(
        zip_buffer,
        mimetype='application/zip',
        as_attachment=True,
        download_name='fl_middleware_config.zip'
    )

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', DEFAULTS['PORT']))
    print(f"Iniciando app en http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)

