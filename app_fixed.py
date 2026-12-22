import os, io, re, json, time, base64, hmac, hashlib, secrets, datetime, html as _h
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import faiss, cv2, joblib, streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from torchvision import models, transforms
from sklearn.cluster import KMeans

st.set_page_config(page_title="StyleSearch AI", page_icon="👗", layout="wide", initial_sidebar_state="expanded")

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
S = st.session_state

# =====================================================================
# MODEL CODE (Real-ESRGAN = SRGAN family)
# =====================================================================
class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2*gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3*gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4*gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)
    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x

class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)
    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

class RRDBNet(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)
    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))

# ✅ FIX 1: @st.cache_resource ko function se chipka diya
@st.cache_resource
def load_all():
    df = pd.read_csv(os.path.join(OUT_DIR, 'catalog_full.csv'))
    index = faiss.read_index(os.path.join(OUT_DIR, 'catalog.faiss'))
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    resnet.fc = torch.nn.Identity()
    resnet = resnet.to(device).eval()
    net = RRDBNet()
    state = torch.load(os.path.join(OUT_DIR, 'RealESRGAN_x4plus.pth'), map_location='cpu')
    net.load_state_dict(state.get('params_ema', state.get('params', state)), strict=True)
    net = net.to(device).eval()
    svm_t = joblib.load(os.path.join(OUT_DIR, 'svm_articleType.pkl'))
    svm_u = joblib.load(os.path.join(OUT_DIR, 'svm_usage.pkl'))
    return df, index, resnet, net, svm_t, svm_u

# ✅ FIX 4: load_all() ko try/except mein wrap kiya
try:
    df, index, resnet, net, svm_type, svm_usage = load_all()
except Exception as e:
    st.error(f"❌ Failed to load required files:\n\n`{e}`\n\nPlease run `build_index.ipynb` first to generate all required files in `outputs/` folder.")
    st.stop()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def embed_raw(img):
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        v = resnet(x).cpu().numpy()
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype('float32')

def embed(img):
    return embed_raw(img)

def enhance(img):
    x = torch.from_numpy(np.array(img)).float().div(255).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        y = net(x).clamp(0, 1)
    y = (y.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(y)

def degrade(img, max_side=80, seed=1):
    np.random.seed(seed)
    w, h = img.size
    s = max_side / max(w, h)
    small = img.resize((max(1, int(w*s)), max(1, int(h*s))), Image.BICUBIC)
    arr = np.array(small).astype(np.float32)
    arr = cv2.GaussianBlur(arr, (0, 0), 1.2)
    arr += np.random.normal(0, 8, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    _, enc = cv2.imencode('.jpg', arr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 40])
    return Image.fromarray(cv2.imdecode(enc, 1)[:, :, ::-1])

PALETTE = {
    'Black': (0,0,0), 'White': (255,255,255), 'Grey': (128,128,128),
    'Red': (200,30,30), 'Blue': (30,70,180), 'Navy Blue': (20,30,90),
    'Green': (40,140,60), 'Yellow': (240,220,50), 'Orange': (240,140,30),
    'Pink': (240,150,180), 'Purple': (120,50,150), 'Brown': (110,70,40),
    'Beige': (220,200,160), 'Maroon': (110,20,40),
}
HEX = {'Black':'#111111','White':'#ffffff','Grey':'#888888','Red':'#d62828','Blue':'#2a52be',
       'Navy Blue':'#14213d','Green':'#2e8b57','Yellow':'#f4d03f','Orange':'#f39c12','Pink':'#f4a6c0',
       'Purple':'#7d3c98','Brown':'#6e4b2a','Beige':'#dcc9a3','Maroon':'#6d1a36','Steel':'#9aa5ae',
       'Silver':'#c0c0c0','Gold':'#d4af37','Tan':'#c8a27a','Cream':'#f5ecd0'}
def hexc(name): return HEX.get(name, '#8a84a8')

# ✅ FIX 2: Duplicate _lab() hata diya — sirf ek
def _lab(c):
    return cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)

def rgb_to_name(rgb):
    x = _lab([int(v) for v in rgb])
    w = np.array([0.6, 1.0, 1.0])
    return min(PALETTE, key=lambda n: np.linalg.norm((x - _lab(PALETTE[n])) * w))

def segment_and_colors(img):
    arr = np.array(img)
    s = 300 / max(arr.shape[:2])
    if s < 1:
        arr = cv2.resize(arr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = arr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w*0.05), int(h*0.05), int(w*0.9), int(h*0.9))
    try:
        cv2.grabCut(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), mask, rect,
                    np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)  # iterCount=3 (faster)
        fg = np.where((mask == 1) | (mask == 3), 1, 0).astype('uint8')
    except Exception:
        fg = np.ones((h, w), np.uint8)
    seg = arr.copy(); seg[fg == 0] = 255
    px = arr[fg == 1]
    px = px[~np.all(px > 240, axis=1)]
    # ✅ FIX 3: Duplicate skin-tone block hata diya — sirf ek
    if len(px) >= 3:
        ycc = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
        skin = (ycc[:, 1] > 135) & (ycc[:, 1] < 175) & (ycc[:, 2] > 80) & (ycc[:, 2] < 127) & (ycc[:, 0] > 70)
        if (~skin).mean() > 0.35:
            px = px[~skin]
    if len(px) < 3:
        return Image.fromarray(seg), []
    km = KMeans(n_clusters=3, n_init=5, random_state=42).fit(px)
    counts = np.bincount(km.labels_); order = np.argsort(-counts)
    return Image.fromarray(seg), [(km.cluster_centers_[i].astype(int), counts[i] / counts.sum()) for i in order]

COLOR_MATCH = {
    'Black': ['White','Silver','Grey','Gold','Red','Black'],
    'White': ['Black','Navy Blue','Brown','Tan','Silver','Blue'],
    'Blue': ['White','Brown','Tan','Silver','Grey','Beige'],
    'Navy Blue': ['White','Brown','Tan','Silver','Beige','Grey'],
    'Grey': ['Black','White','Silver','Blue','Pink','Maroon'],
    'Red': ['Black','White','Beige','Grey','Brown'],
    'Green': ['Brown','Beige','White','Tan','Black'],
    'Brown': ['Beige','White','Cream','Tan','Blue','Black'],
    'Pink': ['White','Grey','Silver','Beige','Black'],
    'Yellow': ['White','Grey','Brown','Blue','Black'],
    'Purple': ['White','Grey','Silver','Black','Beige'],
    'Beige': ['Brown','White','Tan','Blue','Black'],
    'Maroon': ['Beige','White','Grey','Black','Gold'],
    'Orange': ['White','Brown','Blue','Black','Beige'],
}
NEUTRAL = ['Steel','Silver','Gold','Black','White','Grey','Brown','Tan','Beige','Cream']
FORMAL_BAGS = ['Laptop Bag','Messenger Bag','Handbags','Clutches','Briefcase']

def target_categories(q):
    mc = q['masterCategory']
    if mc == 'Footwear':
        return [('Accessories','Bags'), ('Accessories','Watches'), ('Accessories','Eyewear')]
    if mc == 'Apparel':
        return [('Footwear', None), ('Accessories','Jewellery'), ('Accessories','Bags')]
    if mc == 'Accessories':
        return [('Footwear', None), ('Apparel','Topwear')]
    return [('Footwear', None), ('Accessories', None)]

def complete_look(q, n=4, seed=42):
    colours = COLOR_MATCH.get(q['baseColour'], []) + ['Steel','Silver','Gold']
    out = []
    for mc, sc in target_categories(q):
        pool = df[df['masterCategory'] == mc]
        if sc: pool = pool[pool['subCategory'] == sc]
        if q['gender'] in ('Men','Women','Boys','Girls'):
            pool = pool[pool['gender'].isin([q['gender'], 'Unisex'])]
        if sc == 'Bags' and q['usage'] == 'Formal':
            f = pool[pool['articleType'].isin(FORMAL_BAGS)]
            pool = f if len(f) else pool
        if q['usage'] != 'Unknown':
            u = pool[pool['usage'] == q['usage']]
            pool = u if len(u) else pool
        c = pool[pool['baseColour'].isin(colours)]
        if not len(c): c = pool[pool['baseColour'].isin(NEUTRAL)]
        pool = c if len(c) else pool
        if len(pool):
            out.append(pool.sample(min(n, len(pool)), random_state=seed))
    return pd.concat(out) if out else pd.DataFrame()

# =====================================================================
# STORAGE + AUTH
# =====================================================================
USERS_F = os.path.join(OUT_DIR, 'users.json')
HIST_F  = os.path.join(OUT_DIR, 'history.json')
FAV_F   = os.path.join(OUT_DIR, 'favorites.json')

def jload(p, d):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return d
def jsave(p, o):
    try:
        with open(p, 'w') as f: json.dump(o, f, indent=1)
    except Exception:
        pass
def now(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M')

def _hash(pw, salt): return hashlib.pbkdf2_hmac('sha256', pw.encode(), bytes.fromhex(salt), 100000).hex()
def new_user(pw, role='user'):
    s = secrets.token_hex(16)
    return {'salt': s, 'hash': _hash(pw, s), 'role': role, 'created': now()}

def get_users():
    u = jload(USERS_F, None)
    if not u:
        u = {'admin': new_user('Admin@123', 'admin'), 'demo': new_user('Demo@123', 'user')}
        jsave(USERS_F, u)
    return u

def check_login(name, pw):
    u = get_users().get(name.strip().lower())
    return bool(u) and hmac.compare_digest(u['hash'], _hash(pw, u['salt']))

def register(name, pw, pw2, role='user'):
    name = name.strip().lower()
    if not re.fullmatch(r'[a-z0-9_]{3,20}', name): return False, "Username must be 3-20 letters, numbers or underscores."
    if len(pw) < 6: return False, "Password must be at least 6 characters."
    if pw != pw2: return False, "Passwords do not match."
    u = get_users()
    if name in u: return False, "That username is already taken."
    u[name] = new_user(pw, role); jsave(USERS_F, u)
    return True, "Account created."

def log_history(entry):
    h = jload(HIST_F, []); h.append(entry); jsave(HIST_F, h[-2000:])

def save_look(user, entry):
    f = jload(FAV_F, {}); f.setdefault(user, []).insert(0, entry); f[user] = f[user][:30]; jsave(FAV_F, f)

S.setdefault('auth', False); S.setdefault('user', None); S.setdefault('role', 'user')
S.setdefault('theme', 'dark'); S.setdefault('page', 'Home'); S.setdefault('seed', 42)
S.setdefault('fails', 0); S.setdefault('lock_until', 0.0); S.setdefault('def_sr', True)
S.setdefault('up_ver', 0); S.setdefault('dark_tgl', S.theme == 'dark')

def on_theme(): S.theme = 'dark' if S.dark_tgl else 'light'
def go(p): S.page = p
def logout():
    for k in ('auth', 'user', 'res', 'res_key', 'sample'): S.pop(k, None)
    S.auth = False; S.page = 'Home'

# =====================================================================
# THEME + CSS (same as before — unchanged)
# =====================================================================
THEMES = {
 'dark': {'bg1':'#0b0a1f','bg2':'#1b1245','bg3':'#2a1456','bg4':'#10223f','text':'#ecebff','muted':'#a9a5c9',
          'card':'rgba(255,255,255,.06)','cardsolid':'#1a1740','border':'rgba(255,255,255,.13)',
          'side':'rgba(12,10,32,.95)','shadow':'rgba(161,140,209,.40)','inputbg':'rgba(255,255,255,.07)','blob':'.35'},
 'light': {'bg1':'#f7f4ff','bg2':'#fdeef6','bg3':'#eaf3ff','bg4':'#f3efff','text':'#1f1b3d','muted':'#5d5983',
          'card':'rgba(255,255,255,.72)','cardsolid':'#ffffff','border':'rgba(90,70,170,.16)',
          'side':'rgba(255,255,255,.94)','shadow':'rgba(120,90,200,.28)','inputbg':'rgba(255,255,255,.95)','blob':'.28'},
}
T = THEMES[S.theme]

# NOTE: BASE_CSS — copy from your original file (it's unchanged)
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');
@property --ang { syntax:'<angle>'; initial-value:0deg; inherits:false; }
html, body, .stApp, button, input, textarea { font-family:'Inter',sans-serif !important; }
.stApp { background:linear-gradient(-45deg,var(--bg1),var(--bg2),var(--bg3),var(--bg4)); background-size:400% 400%; animation:bgShift 22s ease infinite; }
@keyframes bgShift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] p { color:var(--text); }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display:none !important; }
[data-testid="stHeader"] { background:transparent; }
.block-container { padding-top:1.2rem !important; max-width:1250px; position:relative; z-index:1; }
.blob { position:fixed; border-radius:50%; filter:blur(95px); opacity:var(--blobop); z-index:0; pointer-events:none; animation:floaty 14s ease-in-out infinite; }
.b1 { width:380px; height:380px; background:#a18cd1; top:-90px; left:-90px; }
.b2 { width:440px; height:440px; background:#fbc2eb; bottom:-130px; right:-110px; animation-delay:-6s; }
.b3 { width:300px; height:300px; background:#8fd3f4; top:40%; right:30%; animation-delay:-10s; opacity:.18; }
@keyframes floaty { 50% { transform:translate(40px,60px) scale(1.15); } }
@keyframes fadeUp { from{opacity:0;transform:translateY(26px)} to{opacity:1;transform:none} }
@keyframes fadeDown { from{opacity:0;transform:translateY(-18px)} to{opacity:1;transform:none} }
@keyframes pop { 0%{opacity:0;transform:scale(.6)} 70%{transform:scale(1.08)} 100%{opacity:1;transform:scale(1)} }
@keyframes pulse { 50%{transform:scale(1.07)} }
@keyframes ping { 0%{box-shadow:0 0 0 0 rgba(46,204,113,.6)} 100%{box-shadow:0 0 0 10px rgba(46,204,113,0)} }
@keyframes shine { to { background-position:200% center; } }
@keyframes spin { to { --ang:360deg; } }
@keyframes bob { 0%,100%{transform:translateY(0) rotate(-4deg)} 50%{transform:translateY(-18px) rotate(5deg)} }
@keyframes scroll { from{transform:translateX(0)} to{transform:translateX(-50%)} }
@keyframes grow { from{width:0} to{width:var(--w)} }
[data-testid="stSidebar"] { background:var(--side) !important; backdrop-filter:blur(14px); border-right:1px solid var(--border); }
.sb-brand { display:flex; gap:.7rem; align-items:center; margin:.2rem 0 1rem; }
.sb-name { font-family:'Playfair Display',serif; font-weight:700; font-size:1.15rem; }
.sb-tag { font-size:.7rem; color:var(--muted); letter-spacing:.1em; }
.usercard { display:flex; gap:.8rem; align-items:center; padding:.8rem; border-radius:16px; background:var(--card); border:1px solid var(--border); margin-bottom:.6rem; }
.avatar { width:42px; height:42px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:700; color:#1a1040; background:linear-gradient(135deg,#a18cd1,#fbc2eb); }
.uname { font-weight:600; }
.rolebadge { display:inline-block; margin-top:2px; padding:1px 10px; border-radius:999px; font-size:.68rem; font-weight:700; color:#1a1040; text-transform:uppercase; letter-spacing:.06em; }
.role-admin { background:linear-gradient(135deg,#f6d365,#fda085); }
.role-user { background:linear-gradient(135deg,#a18cd1,#fbc2eb); }
.navlabel { font-size:.68rem; letter-spacing:.16em; color:var(--muted); margin:1.1rem 0 .4rem; }
.sbfoot { margin-top:1.2rem; font-size:.74rem; color:var(--muted); line-height:1.5; }
[data-testid="stSidebar"] .stButton>button { justify-content:flex-start; padding:.55rem .9rem; background:transparent; border:1px solid transparent; }
[data-testid="stSidebar"] .stButton>button:hover { background:var(--card); border-color:var(--border); }
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button {
  border-radius:12px; font-weight:600; border:1px solid var(--border); background:var(--card); color:var(--text); transition:.25s; }
.stButton>button:hover, .stDownloadButton>button:hover, [data-testid="stFormSubmitButton"]>button:hover {
  transform:translateY(-2px); box-shadow:0 10px 24px var(--shadow); border-color:#a18cd1; }
button[data-testid^="stBaseButton-primary"], button[kind^="primary"] {
  background:linear-gradient(135deg,#a18cd1,#fbc2eb) !important; color:#1a1040 !important; border:none !important; }
button[data-testid^="stBaseButton-primary"] p, button[kind^="primary"] p { color:#1a1040 !important; font-weight:700; }
.stTextInput input, [data-baseweb="input"], [data-baseweb="base-input"] { background:var(--inputbg) !important; color:var(--text) !important; border-radius:12px !important; }
[data-testid="stForm"] { background:var(--card); border:1px solid var(--border); border-radius:20px; padding:1.3rem; backdrop-filter:blur(12px); }
[data-testid="stFileUploaderDropzone"] { background:var(--card); border:2px dashed #a18cd1; border-radius:20px; padding:1.4rem; transition:.3s; }
[data-testid="stFileUploaderDropzone"]:hover { border-color:#fbc2eb; box-shadow:0 0 30px var(--shadow); }
[data-testid="stFileUploaderDropzone"] * { color:var(--text); }
[data-testid="stFileUploaderDropzone"] button { background:linear-gradient(135deg,#a18cd1,#fbc2eb) !important; color:#1a1040 !important; border:none; }
[data-testid="stFileUploaderDropzone"] button * { color:#1a1040 !important; }
.stTabs [data-baseweb="tab"] p { font-weight:600; }
.topbar { display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap; padding:.9rem 1.3rem; border-radius:20px;
          background:var(--card); border:1px solid var(--border); backdrop-filter:blur(14px); margin-bottom:1.4rem; animation:fadeDown .7s both; }
.tb-l { display:flex; align-items:center; gap:.9rem; }
.logo { width:42px; height:42px; border-radius:13px; display:flex; align-items:center; justify-content:center; font-size:1.4rem;
        background:linear-gradient(135deg,#a18cd1,#fbc2eb); box-shadow:0 6px 18px var(--shadow); animation:pulse 3s ease-in-out infinite; }
.tb-title { font-family:'Playfair Display',serif; font-size:1.5rem; font-weight:700; line-height:1.2; }
.tb-sub { font-size:.82rem; color:var(--muted); }
.pill { display:inline-flex; align-items:center; gap:.45rem; padding:.3rem .8rem; border-radius:999px; font-size:.76rem; background:var(--card); border:1px solid var(--border); margin-left:.4rem; }
.live { width:8px; height:8px; border-radius:50%; background:#2ecc71; animation:ping 1.8s infinite; }
.footer { margin-top:3rem; padding:1.3rem 1.6rem; border-radius:20px; background:var(--card); border:1px solid var(--border); display:flex; justify-content:space-between;
          gap:1rem; flex-wrap:wrap; align-items:center; font-size:.82rem; color:var(--muted); }
.footer b { color:var(--text); }
.stack span { display:inline-block; margin:2px 3px; padding:2px 10px; border-radius:999px; border:1px solid var(--border); background:var(--card); }
.glow { position:relative; border-radius:26px; border:2px solid transparent;
        background:linear-gradient(var(--cardsolid),var(--cardsolid)) padding-box, conic-gradient(from var(--ang),#a18cd1,#fbc2eb,#8fd3f4,#a18cd1) border-box;
        animation:spin 6s linear infinite, fadeUp .8s both; }
.hero { display:flex; justify-content:space-between; align-items:center; gap:1rem; padding:2.2rem 2.4rem; min-height:230px; overflow:hidden; margin-bottom:1.2rem; }
.hero-r { position:relative; width:300px; height:190px; flex-shrink:0; }
.fl { position:absolute; font-size:2.6rem; width:74px; height:74px; display:flex; align-items:center; justify-content:center; border-radius:22px;
      background:var(--card); border:1px solid var(--border); backdrop-filter:blur(8px); animation:bob 6s ease-in-out infinite; box-shadow:0 10px 30px var(--shadow); }
.f1{top:0;left:10px} .f2{top:10px;left:110px;animation-delay:-1s} .f3{top:0;left:210px;animation-delay:-2s}
.f4{top:100px;left:50px;animation-delay:-3s} .f5{top:110px;left:150px;animation-delay:-4s} .f6{top:95px;left:240px;animation-delay:-5s;font-size:2.2rem}
.eyebrow { font-size:.75rem; letter-spacing:.3em; color:var(--muted); font-weight:600; }
.brand { font-family:'Playfair Display',serif; font-size:3.6rem; font-weight:800; line-height:1.1; margin:.2rem 0;
         background:linear-gradient(90deg,#ff9a9e,#a18cd1,#8fd3f4,#fbc2eb,#ff9a9e); background-size:200% auto;
         -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; animation:shine 6s linear infinite; }
.tagline { color:var(--muted); font-size:1.02rem; max-width:560px; line-height:1.6; }
.marq { overflow:hidden; border-radius:999px; border:1px solid var(--border); background:var(--card); margin:1.2rem 0; }
.marq .track { display:inline-block; white-space:nowrap; padding:.75rem 0; animation:scroll 30s linear infinite; }
.marq span { margin:0 1.4rem; font-size:.92rem; }
.fgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; }
.fcard { padding:1.2rem; border-radius:20px; background:var(--card); border:1px solid var(--border); transition:.3s; animation:fadeUp .7s both; }
.fcard:hover { transform:translateY(-6px); box-shadow:0 16px 36px var(--shadow); }
.ficon { font-size:1.8rem; }
.ftitle { font-weight:700; margin:.5rem 0 .25rem; }
.ftext { font-size:.85rem; color:var(--muted); line-height:1.5; }
.sec { font-family:'Playfair Display',serif; font-size:1.7rem; margin:2.2rem 0 .9rem; display:flex; align-items:center; gap:.7rem; animation:fadeUp .7s both; }
.sec::after { content:''; flex:1; height:1px; background:linear-gradient(90deg,var(--border),transparent); }
.sub { font-weight:600; margin:1.1rem 0 .6rem; font-size:1.02rem; }
.muted { color:var(--muted); } .small { font-size:.8rem; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr)); gap:18px; }
.card { background:var(--card); backdrop-filter:blur(14px); border:1px solid var(--border); border-radius:20px; padding:12px; transition:transform .35s, box-shadow .35s; animation:fadeUp .7s both; }
.card:hover { transform:translateY(-8px) scale(1.02); box-shadow:0 18px 40px var(--shadow); }
.imgwrap { overflow:hidden; border-radius:14px; background:#fff; aspect-ratio:3/4; display:flex; align-items:center; justify-content:center; }
.imgwrap img { width:100%; height:100%; object-fit:contain; transition:transform .5s; }
.card:hover .imgwrap img { transform:scale(1.1); }
.title { margin-top:.65rem; font-weight:600; font-size:.95rem; }
.cap { margin-top:.25rem; font-size:.82rem; color:var(--muted); display:flex; justify-content:space-between; align-items:center; }
.badge { background:linear-gradient(135deg,#a18cd1,#fbc2eb); color:#1a1040; font-weight:700; padding:2px 9px; border-radius:999px; font-size:.75rem; }
.dot { width:12px; height:12px; border-radius:50%; display:inline-block; margin-right:6px; border:1px solid rgba(128,128,128,.6); vertical-align:middle; }
.chip { display:inline-flex; align-items:center; padding:.55rem 1.05rem; margin:.25rem .5rem .25rem 0; border-radius:14px;
        background:linear-gradient(135deg,rgba(161,140,209,.28),rgba(251,194,235,.16)); border:1px solid var(--border); animation:pop .6s both; }
.chip b { margin-left:.45rem; }
.empty { text-align:center; padding:2.5rem; border-radius:22px; background:var(--card); border:1px dashed var(--border); animation:fadeUp .9s both; color:var(--muted); }
.empty .big { font-size:3rem; animation:bob 5s ease-in-out infinite; }
.look { display:flex; gap:1rem; align-items:center; margin:1.2rem 0 .6rem; }
.lthumb { width:64px; height:64px; border-radius:14px; object-fit:cover; background:#fff; border:1px solid var(--border); }
.barrow { display:flex; align-items:center; gap:14px; margin:12px 0; }
.barlabel { width:250px; font-size:.9rem; flex-shrink:0; }
.bartrack { flex:1; height:26px; border-radius:999px; background:var(--card); border:1px solid var(--border); overflow:hidden; }
.barfill { height:100%; width:0; border-radius:999px; background:linear-gradient(90deg,#a18cd1,#fbc2eb); animation:grow 1.4s cubic-bezier(.2,.8,.2,1) forwards;
           display:flex; align-items:center; justify-content:flex-end; padding-right:10px; font-weight:700; font-size:.78rem; color:#1a1040; }
.tbl-wrap { border-radius:16px; border:1px solid var(--border); background:var(--card); overflow-x:auto; animation:fadeUp .6s both; }
.trow { display:grid; gap:.6rem; padding:.7rem 1rem; border-bottom:1px solid var(--border); font-size:.88rem; align-items:center; }
.trow:last-child { border-bottom:none; }
.thead { font-size:.7rem; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }
.trow:not(.thead):hover { background:rgba(161,140,209,.12); }
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }
</style>
"""

def inject_css():
    root = ':root{' + ';'.join(f'--{k}:{v}' for k, v in T.items() if k != 'blob') + f';--blobop:{T["blob"]}' + '}'
    st.markdown(f'<style>{root}</style>', unsafe_allow_html=True)
    st.markdown(BASE_CSS, unsafe_allow_html=True)
    st.markdown('<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>', unsafe_allow_html=True)
    if not S.auth:
        st.markdown('<style>[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"]{display:none !important}</style>',
                    unsafe_allow_html=True)

# =====================================================================
# HTML HELPERS + ✅ FIX 5 & 6: Drive I/O error handling
# =====================================================================
def H(s): st.markdown(re.sub(r'\s*\n\s*', '', s.strip()), unsafe_allow_html=True)

def b64(img, size=360, q=88):
    im = img.copy(); im.thumbnail((size, size))
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=q)
    return base64.b64encode(buf.getvalue()).decode()

# ✅ FIX 5: Retry logic + placeholder for Drive I/O errors
@st.cache_data(show_spinner=False)
def _placeholder_b64():
    """Return a grey placeholder image as base64."""
    im = Image.new('RGB', (200, 200), (230, 230, 235))
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=80)
    return base64.b64encode(buf.getvalue()).decode()

@st.cache_data(show_spinner=False)
def b64_path(path):
    """Load image from path with retry logic for Google Drive I/O errors."""
    # Try 3 times with small delay
    for attempt in range(3):
        try:
            img = Image.open(path).convert('RGB')
            return b64(img)
        except (OSError, IOError) as e:
            if attempt < 2:
                time.sleep(0.3)  # wait 300ms and retry
                continue
            # All retries failed — return placeholder
            return _placeholder_b64()
        except Exception:
            return _placeholder_b64()
    return _placeholder_b64()

def card(b, title, sub='', badge='', delay=0.0, dot=None):
    d = f'<span class="dot" style="background:{dot}"></span>' if dot else ''
    bd = f'<span class="badge">{badge}</span>' if badge else ''
    return (f'<div class="card" style="animation-delay:{delay:.2f}s"><div class="imgwrap"><img src="data:image/jpeg;base64,{b}"/></div>'
            f'<div class="title">{title}</div><div class="cap"><span>{d}{sub}</span>{bd}</div></div>')

def grid(cards): return '<div class="grid">' + ''.join(cards) + '</div>'

def product_cards(rows, score=True):
    cs = []
    for i, (_, r) in enumerate(rows.iterrows()):
        try:
            b = b64_path(r['image_path'])
            cs.append(card(b, str(r['articleType']), str(r['baseColour']),
                           f"{r['score']*100:.0f}%" if score else '', i*0.09, hexc(r['baseColour'])))
        except Exception:
            # Skip if any row has bad data
            continue
    if not cs:
        return '<div class="empty"><div class="big">🖼️</div>Could not load any images. Try refreshing the page.</div>'
    return grid(cs)

def html_table(cols, rows):
    if not rows: return '<div class="empty">No data yet.</div>'
    stl = f'grid-template-columns:repeat({len(cols)},minmax(0,1fr))'
    head = f'<div class="trow thead" style="{stl}">' + ''.join(f'<div>{_h.escape(str(c))}</div>' for c in cols) + '</div>'
    body = ''.join(f'<div class="trow" style="{stl}">' + ''.join(f'<div>{_h.escape(str(v))}</div>' for v in r) + '</div>' for r in rows)
    return f'<div class="tbl-wrap">{head}{body}</div>'

def bars(rows):
    out = ''
    for i, (label, v, disp) in enumerate(rows):
        out += (f'<div class="barrow"><div class="barlabel">{label}</div><div class="bartrack">'
                f'<div class="barfill" style="--w:{max(v,0.04)*100:.1f}%;animation-delay:{i*0.15:.2f}s">{disp}</div></div></div>')
    return out

def marquee():
    items = ["👗 Dresses","👕 Topwear","👟 Footwear","👜 Bags","⌚ Watches","💍 Jewellery","🕶️ Eyewear","✨ SRGAN","🔎 FAISS","🏷️ SVM","✂️ GrabCut"]
    one = ''.join(f'<span>{i}</span>' for i in items)
    return f'<div class="marq"><div class="track">{one}{one}</div></div>'

COUNTER_HTML = """<style>
body{margin:0;font-family:Inter,Segoe UI,sans-serif}
.g{display:grid;grid-template-columns:repeat(__N__,1fr);gap:14px}
.c{background:__BG__;border:1px solid __BR__;border-radius:18px;padding:18px 10px;text-align:center;color:__TX__}
.n{font-size:2rem;font-weight:800;background:linear-gradient(90deg,#a18cd1,#f093b8);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.l{color:__MU__;font-size:.82rem;margin-top:4px}
</style><div class="g">__CELLS__</div>
<script>
document.querySelectorAll('.n').forEach(function(el){
 var v=parseFloat(el.dataset.v),d=parseInt(el.dataset.d),s=el.dataset.s,p=el.dataset.p,t0=null;
 function step(ts){ if(!t0)t0=ts; var k=Math.min((ts-t0)/1400,1); var e=1-Math.pow(1-k,3);
  el.textContent=p+(v*e).toLocaleString(undefined,{minimumFractionDigits:d,maximumFractionDigits:d})+s;
  if(k<1)requestAnimationFrame(step);}
 requestAnimationFrame(step);
});
</script>"""

def counters(items):
    cells = ''.join(f'<div class="c"><div class="n" data-v="{v}" data-s="{s}" data-d="{d}" data-p="{p}">0</div><div class="l">{l}</div></div>'
                    for l, v, s, d, p in items)
    html = (COUNTER_HTML.replace('__N__', str(len(items))).replace('__CELLS__', cells).replace('__BG__', T['cardsolid'])
            .replace('__BR__', T['border']).replace('__TX__', T['text']).replace('__MU__', T['muted']))
    components.html(html, height=118)

def get_metrics():
    m = {'clean': 0.753, 'bad': 0.270, 'enh': 0.421}
    try:
        r = pd.read_csv(os.path.join(OUT_DIR, 'precision_comparison.csv'))
        m['clean'], m['bad'], m['enh'] = [float(x) for x in r['Precision@5'].tolist()[:3]]
    except Exception:
        pass
    return m

# =====================================================================
# HEADER / FOOTER / SIDEBAR
# =====================================================================
PAGES = {
 'Home': ("Dashboard", "Your AI fashion stylist at a glance"),
 'Style Search': ("Style Search", "Upload a photo, enhance it, find matches and complete the look"),
 'My Wardrobe': ("My Wardrobe", "Saved looks and your search history"),
 'Model Insights': ("Model Insights", "Evaluation results and system performance"),
 'About': ("About", "Project NOVÉRA, team and technology"),
 'Settings': ("Settings", "Account and preferences"),
 'Admin Panel': ("Admin Panel", "Users, system health and activity"),
}
USER_PAGES = [("Home","🏠"),("Style Search","🔍"),("My Wardrobe","💾"),("Model Insights","📊"),("About","ℹ️"),("Settings","⚙️")]
ADMIN_PAGES = [("Admin Panel","🛠️")]

def header(title, sub):
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode'
    today = datetime.datetime.now().strftime('%a, %d %b %Y')
    H(f'''<div class="topbar"><div class="tb-l"><div class="logo">👗</div><div><div class="tb-title">{title}</div><div class="tb-sub">{sub}</div></div></div>
    <div><span class="pill"><span class="live"></span>Online</span><span class="pill">⚡ {gpu}</span><span class="pill">📅 {today}</span>
    <span class="pill rolebadge role-{S.role}" style="margin-top:0">{S.role}</span></div></div>''')

def footer():
    yr = datetime.datetime.now().year
    H(f'''<div class="footer"><div><b>StyleSearch AI</b> · Project NOVÉRA<br>© {yr} · Bahria University, Karachi Campus · Dept. of Software Engineering · CSL-411</div>
    <div class="stack"><span>PyTorch</span><span>ResNet50</span><span>Real-ESRGAN</span><span>FAISS</span><span>OpenCV</span><span>scikit-learn</span><span>Streamlit</span></div></div>''')

def sidebar():
    with st.sidebar:
        H('<div class="sb-brand"><div class="logo">👗</div><div><div class="sb-name">StyleSearch AI</div><div class="sb-tag">PROJECT NOVÉRA</div></div></div>')
        H(f'<div class="usercard"><div class="avatar">{S.user[0].upper()}</div><div><div class="uname">{S.user}</div><span class="rolebadge role-{S.role}">{S.role}</span></div></div>')
        H('<div class="navlabel">MENU</div>')
        for name, icon in USER_PAGES + (ADMIN_PAGES if S.role == 'admin' else []):
            st.button(f"{icon}  {name}", key=f"nav_{name}", use_container_width=True,
                      type="primary" if S.page == name else "secondary", on_click=go, args=(name,))
        H('<div class="navlabel">PREFERENCES</div>')
        st.toggle("🌙 Dark mode", key="dark_tgl", on_change=on_theme)
        st.button("🚪 Sign out", key="logout", use_container_width=True, on_click=logout)
        H(f'<div class="sbfoot">Catalog: {len(df):,} items<br>Device: {device}<br>v1.0 · CSL-411</div>')

# =====================================================================
# LOGIN PAGE
# =====================================================================
def login_page():
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        H(f'''<div class="eyebrow" style="margin-top:2rem">AI FASHION STYLIST</div><div class="brand" style="font-size:3.4rem">StyleSearch AI</div>
        <div class="tagline">Upload any garment photo, even a blurry one. We enhance it with SRGAN, find look-alikes with ResNet50 and FAISS, and complete the outfit.</div>
        <div class="fgrid" style="margin-top:1.6rem">
        <div class="fcard"><div class="ficon">✨</div><div class="ftitle">SRGAN enhancement</div><div class="ftext">Recovers detail from low quality mobile photos.</div></div>
        <div class="fcard" style="animation-delay:.15s"><div class="ficon">🔎</div><div class="ftitle">Visual search</div><div class="ftext">Top-5 similar products from the catalog.</div></div>
        <div class="fcard" style="animation-delay:.3s"><div class="ficon">👗</div><div class="ftitle">Complete the Look</div><div class="ftext">Matching shoes, jewellery and bags.</div></div></div>
        {marquee()}''')
    with c2:
        st.toggle("🌙 Dark mode", key="dark_tgl", on_change=on_theme)
        H('<div class="sec" style="margin-top:.6rem">👋 Welcome</div>')
        t1, t2 = st.tabs(["🔐 Sign in", "✨ Create account"])
        with t1:
            with st.form("login_form"):
                u = st.text_input("Username")
                p = st.text_input("Password", type="password")
                ok = st.form_submit_button("Sign in", type="primary", use_container_width=True)
            if ok:
                if time.time() < S.lock_until:
                    st.error(f"Too many attempts. Try again in {int(S.lock_until - time.time())}s.")
                elif check_login(u, p):
                    S.auth = True; S.user = u.strip().lower(); S.role = get_users()[S.user]['role']
                    S.fails = 0; S.page = 'Home'
                    st.rerun()
                else:
                    S.fails += 1
                    if S.fails >= 5:
                        S.lock_until = time.time() + 30; S.fails = 0
                    st.error("Invalid username or password.")
        with t2:
            with st.form("reg_form"):
                ru = st.text_input("Choose a username")
                rp = st.text_input("Password", type="password", key="rp1")
                rp2 = st.text_input("Confirm password", type="password", key="rp2")
                rok = st.form_submit_button("Create account", type="primary", use_container_width=True)
            if rok:
                good, msg = register(ru, rp, rp2)
                (st.success if good else st.error)(msg + (" You can sign in now." if good else ""))

# =====================================================================
# PAGES
# =====================================================================
def page_home():
    m = get_metrics()
    H(f'''<div class="glow hero"><div><div class="eyebrow">WELCOME BACK, {S.user.upper()}</div><div class="brand">StyleSearch AI</div>
    <div class="tagline">Upload any garment photo, even a blurry one. We enhance it with SRGAN, find look-alikes with ResNet50 and FAISS, and complete the outfit.</div></div>
    <div class="hero-r"><span class="fl f1">👗</span><span class="fl f2">👟</span><span class="fl f3">👜</span><span class="fl f4">⌚</span><span class="fl f5">💍</span><span class="fl f6">🕶️</span></div></div>''')
    st.button("🔍 Start styling", type="primary", on_click=go, args=("Style Search",))
    H(marquee())
    counters([("Catalog items", len(df), "", 0, ""), ("Precision@5 (clean)", m['clean']*100, "%", 1, ""),
              ("SRGAN gain (points)", (m['enh']-m['bad'])*100, "", 1, "+"), ("SVM style accuracy", 91.3, "%", 1, "")])
    H('<div class="sec">⚙️ How it works</div>')
    steps = [("📤","Upload","Any JPG, PNG or WEBP garment photo."),("✨","SRGAN Enhance","Real-ESRGAN upscales low quality images 4x."),
             ("✂️","GrabCut","OpenCV separates the garment and finds dominant colours."),("🔎","ResNet50 + FAISS","2048-d embeddings and Top-5 cosine search."),
             ("🏷️","SVM Style","Predicts category and style (Casual, Formal...)."),("👗","Complete the Look","Colour and usage aware cross-category matches.")]
    H('<div class="fgrid">' + ''.join(f'<div class="fcard" style="animation-delay:{i*.1:.1f}s"><div class="ficon">{a}</div><div class="ftitle">{b}</div><div class="ftext">{c}</div></div>'
                                      for i, (a, b, c) in enumerate(steps)) + '</div>')
    hist = [h for h in jload(HIST_F, []) if h.get('user') == S.user][::-1][:5]
    H('<div class="sec">🕒 Recent activity</div>')
    H(html_table(["Time", "Category", "Style", "Colour", "SRGAN"],
                 [[h['time'], h['category'], h['style'], h['colour'], 'Yes' if h['enhanced'] else 'No'] for h in hist]))

def shuffle(): S.seed = int(np.random.randint(0, 10**6))
def pick_random():
    S.up_ver += 1; S.sample = df.sample(1)['image_path'].iloc[0]
def do_save():
    r = S.res; recs = S.get('cur_recs')
    if recs is None or not len(recs): return
    save_look(S.user, {'time': now(), 'category': str(r['art']), 'colour': str(r['colour']), 'style': str(r['usage']),
                       'thumb': b64(r['original'], 160, 70), 'items': [int(x) for x in recs['id']]})
    st.toast("Look saved to My Wardrobe", icon="💾")

def analyse(original, use_sr, simulate):
    t0 = time.time()
    query = degrade(original) if simulate else original
    w, h = query.size
    enhanced = None
    if use_sr and max(w, h) <= 256:
        st.write("✨ Enhancing image with SRGAN"); enhanced = enhance(query)
    elif use_sr:
        st.write("✨ Image is already high resolution, enhancement skipped")
    final = enhanced if enhanced is not None else query
    st.write("✂️ Removing background and extracting colours")
    seg, cols = segment_and_colors(final)
    st.write("🏷️ Predicting category and style")
    qv = embed_raw(final)
    art = svm_type.predict(qv)[0]; usage = svm_usage.predict(qv)[0]
    st.write("🔎 Searching the catalog")
    colour_q = rgb_to_name(cols[0][0]) if cols else 'Unknown'
    def _search(vec, k=5):
        sc, idx = index.search(vec, 100)
        cand = df.iloc[idx[0]].assign(score=sc[0])
        rank = cand['score'] + 0.05*(cand['articleType'] == art) + 0.02*(cand['baseColour'] == colour_q)
        return cand.loc[rank.sort_values(ascending=False).index].head(k)
    top5 = _search(qv)
    top5_raw = _search(embed_raw(query)) if enhanced is not None else None
    colour = rgb_to_name(cols[0][0]) if cols else 'Unknown'
    gender = top5['gender'].mode().iloc[0]
    row = df[df['articleType'] == art].iloc[0]
    q = {'masterCategory': row['masterCategory'], 'subCategory': row['subCategory'],
         'articleType': art, 'baseColour': colour, 'usage': usage, 'gender': gender}
    return dict(original=original, query=query, enhanced=enhanced, final=final, seg=seg, cols=cols, top5=top5, top5_raw=top5_raw,
                art=art, usage=usage, colour=colour, gender=gender, q=q, secs=time.time()-t0, w=w, h=h)

def page_search():
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        up = st.file_uploader("Drop a garment image here", type=["jpg", "jpeg", "png", "webp"], key=f"up_{S.up_ver}")
    with c2:
        use_sr = st.toggle("✨ SRGAN enhancement", value=S.def_sr, key="use_sr")
        simulate = st.toggle("📱 Simulate blurry mobile photo", key="simulate", help="Degrades the image so the SRGAN stage can be demonstrated")
        st.button("🎲 Random catalog item", on_click=pick_random, use_container_width=True)
    src = up if up is not None else S.get('sample')
    if src is None:
        H('<div class="empty"><div class="big">👗</div><h3>Nothing uploaded yet</h3>Upload a photo, or press <b>Random catalog item</b> to try the demo.</div>')
        return
    skey = ("up", getattr(up, 'file_id', None) or (up.name, up.size)) if up is not None else ("sample", src)
    key = (skey, bool(use_sr), bool(simulate))
    if S.get('res_key') != key:
        try:
            original = Image.open(io.BytesIO(up.getvalue())).convert('RGB') if up is not None else Image.open(src).convert('RGB')
        except Exception:
            st.error("This image could not be processed. Please upload a valid JPG or PNG file.")
            return
        with st.status("Analysing your look...", expanded=True) as status:
            res = analyse(original, use_sr, simulate)
            status.update(label="Analysis complete", state="complete", expanded=False)
        S.res, S.res_key = res, key
        log_history({'user': S.user, 'time': now(), 'category': str(res['art']), 'style': str(res['usage']), 'colour': str(res['colour']),
                     'gender': str(res['gender']), 'enhanced': res['enhanced'] is not None, 'simulated': bool(simulate),
                     'top1': str(res['top5'].iloc[0]['articleType']), 'secs': round(res['secs'], 2)})
    res = S.res
    H(''.join(f'<span class="chip">{a}<b>{b}</b></span>' for a, b in
              [('⏱️ Processing', f"{res['secs']:.1f}s"), ('📐 Query size', f"{res['w']}x{res['h']}"),
               ('✨ SRGAN', 'Applied' if res['enhanced'] is not None else 'Skipped')]))

    H('<div class="sec">🖼️ Image pipeline</div>')
    stages = [("Uploaded", res['original'])]
    if res['query'] is not res['original']: stages.append(("Simulated low quality", res['query']))
    if res['enhanced'] is not None: stages.append(("SRGAN enhanced", res['enhanced']))
    stages.append(("GrabCut", res['seg']))
    H(grid([card(b64(im, 420), t, f"{im.size[0]}x{im.size[1]}", '', i*0.12) for i, (t, im) in enumerate(stages)]))

    H('<div class="sec">🏷️ Detected attributes</div>')
    H(''.join([f'<span class="chip">Category<b>{res["art"]}</b></span>', f'<span class="chip" style="animation-delay:.1s">Style<b>{res["usage"]}</b></span>',
               f'<span class="chip" style="animation-delay:.2s"><span class="dot" style="background:{hexc(res["colour"])}"></span>Colour<b>{res["colour"]}</b></span>',
               f'<span class="chip" style="animation-delay:.3s">Gender<b>{res["gender"]}</b></span>']))
    if res['cols']:
        pal = ''
        for i, (c, frac) in enumerate(res['cols']):
            hx = '#%02x%02x%02x' % tuple(int(v) for v in c)
            pal += f'<span class="chip" style="animation-delay:{.4+i*.1:.1f}s"><span class="dot" style="background:{hx}"></span>{rgb_to_name(c)}<b>{frac*100:.0f}%</b></span>'
        H('<div class="sub">Dominant colours</div>' + pal)

    H('<div class="sec">🔎 Top-5 similar products</div>')
    if res['top5_raw'] is not None:
        H('<div class="sub">Without enhancement</div>' + product_cards(res['top5_raw']))
        H('<div class="sub">With SRGAN enhancement</div>' + product_cards(res['top5']))
    else:
        H(product_cards(res['top5']))

    H('<div class="sec">👗 Complete the Look</div>')
    recs = complete_look(res['q'], seed=S.seed)
    S.cur_recs = recs
    a1, a2, a3, _ = st.columns([1, 1, 1, 1.4])
    a1.button("🔀 Shuffle looks", on_click=shuffle, use_container_width=True)
    a2.button("💾 Save this look", on_click=do_save, type="primary", use_container_width=True)
    buf = io.BytesIO(); res['final'].save(buf, 'PNG')
    a3.download_button("⬇️ Enhanced image", buf.getvalue(), "stylesearch_query.png", "image/png", use_container_width=True)
    ICON = {'Footwear': '👟', 'Jewellery': '💍', 'Bags': '👜', 'Watches': '⌚', 'Eyewear': '🕶️', 'Topwear': '👕'}
    if len(recs) == 0:
        st.info("No complementary products were found.")
    else:
        for (mc, scat), g in recs.groupby(['masterCategory', 'subCategory'], sort=False):
            label = 'Footwear' if mc == 'Footwear' else scat
            H(f'<div class="sub">{ICON.get(label, "✨")} {label}</div>' + product_cards(g.assign(score=0), score=False))

def del_look(i):
    f = jload(FAV_F, {}); lst = f.get(S.user, [])
    if 0 <= i < len(lst): lst.pop(i)
    f[S.user] = lst; jsave(FAV_F, f)
def clear_my_history():
    jsave(HIST_F, [h for h in jload(HIST_F, []) if h.get('user') != S.user])

def page_wardrobe():
    favs = jload(FAV_F, {}).get(S.user, [])
    hist = [h for h in jload(HIST_F, []) if h.get('user') == S.user][::-1]
    t1, t2 = st.tabs([f"💾 Saved looks ({len(favs)})", f"📜 History ({len(hist)})"])
    with t1:
        if not favs:
            H('<div class="empty"><div class="big">💾</div><h3>No saved looks yet</h3>Press <b>Save this look</b> on the Style Search page.</div>')
        for i, f in enumerate(favs):
            items = df[df['id'].isin(f['items'])]
            thumb = f['thumb']; cat = f['category']; meta = f"{f['time']} · {f['style']} · {f['colour']}"
            H(f'<div class="look"><img class="lthumb" src="data:image/jpeg;base64,{thumb}"/><div><div class="title">{cat}</div><div class="muted small">{meta}</div></div></div>')
            if len(items): H(product_cards(items.assign(score=0), score=False))
            st.button("🗑️ Remove this look", key=f"dl_{i}", on_click=del_look, args=(i,))
    with t2:
        H(html_table(["Time", "Category", "Style", "Colour", "SRGAN", "Seconds"],
                     [[h['time'], h['category'], h['style'], h['colour'], 'Yes' if h['enhanced'] else 'No', h.get('secs', '')] for h in hist[:100]]))
        if hist: st.button("🧹 Clear my history", on_click=clear_my_history)

def page_insights():
    m = get_metrics()
    gain = (m['enh'] - m['bad']) * 100; rel = (m['enh'] - m['bad']) / max(m['bad'], 1e-9) * 100
    H('<div class="sec">📈 Precision@5 (BR-08)</div>')
    H(bars([("Clean query (reference)", m['clean'], f"{m['clean']:.3f}"), ("Degraded, no enhancement", m['bad'], f"{m['bad']:.3f}"),
            ("Degraded + SRGAN enhancement", m['enh'], f"{m['enh']:.3f}")]))
    H(f'<span class="chip">SRGAN gain<b>+{gain:.1f} points</b></span><span class="chip">Relative improvement<b>+{rel:.0f}%</b></span>')
    H('<div class="muted small" style="margin-top:.6rem">300 random queries (seed 42), full 44,419-image catalog. Relevance = same articleType. '
      'Degradation: 80 px, Gaussian blur sigma 1.2, noise sigma 8, JPEG quality 40.</div>')
    H('<div class="sec">🏷️ Classification accuracy</div>')
    try:
        am = json.load(open(os.path.join(OUT_DIR, 'svm_metrics.json')))
        H(html_table(["Task", "Linear SVM test accuracy"], [[k, f"{v:.1%}"] for k, v in am.items()]))
    except Exception:
        H('<div class="muted">Run the training cell to see accuracy.</div>')
    H('<div class="sec">⚠️ Limitations</div>')
    lim = [("✂️","GrabCut","Struggles when a person or a cluttered background is present; skin tones can leak into the colour palette."),
           ("🎭","GAN detail","Enhancement can invent plausible but wrong details; it cannot recover what the photo never contained."),
           ("🗂️","Catalog","Results are limited to the catalog and its metadata quality."),
           ("🖥️","Scale","Evaluated on 300 sampled queries; commercial scale performance is not assumed.")]
    H('<div class="fgrid">' + ''.join(f'<div class="fcard"><div class="ficon">{a}</div><div class="ftitle">{b}</div><div class="ftext">{c}</div></div>' for a, b, c in lim) + '</div>')

def page_about():
    H('<div class="sec">👩‍💻 Team NOVÉRA</div>')
    team = [("A","Aamnah Attariah","Team Lead · Data & Search","02-131242-041","Dataset, ResNet50 embeddings, FAISS index, Top-5 retrieval."),
            ("I","Iffat Batool","Deep Learning & Vision","02-131242-126","SRGAN enhancement, OpenCV, colour extraction, CNN/SVM."),
            ("K","Kanwal Bibi","Recommender & UI","02-131242-065","Complete the Look logic and the web interface.")]
    H('<div class="fgrid">' + ''.join(f'<div class="fcard" style="animation-delay:{i*.15:.2f}s"><div class="avatar" style="width:54px;height:54px;font-size:1.3rem">{a}</div>'
                                      f'<div class="ftitle">{n}</div><div class="muted small">{r}<br>{e}</div><div class="ftext" style="margin-top:.5rem">{d}</div></div>'
                                      for i, (a, n, r, e, d) in enumerate(team)) + '</div>')
    H('<div class="sec">🎓 Course</div>')
    H(html_table(["Item", "Detail"], [["University", "Bahria University, Karachi Campus"], ["Department", "Software Engineering"],
                                       ["Course", "Artificial Intelligence (CSL 411), BSE-5(B)"], ["Instructor", "Engr. Reema Qaiser Khan"], ["Lab instructor", "Engr. Aamana"]]))
    H('<div class="sec">🧰 Technology</div>')
    H(html_table(["Component", "Technology"], [["Dataset", "Kaggle Fashion Product Images (styles.csv)"], ["Enhancement", "Real-ESRGAN x4 (SRGAN family)"],
        ["Image processing", "OpenCV, GrabCut, KMeans dominant colour"], ["Features", "Pretrained ResNet50 (2048-d)"], ["Search", "FAISS inner product (cosine)"],
        ["Classification", "Linear SVM"], ["Recommendation", "Metadata filtering: category, colour, usage, gender"], ["Web app", "Streamlit"]]))

def page_settings():
    H('<div class="sec">🔑 Change password</div>')
    with st.form("pw_form"):
        old = st.text_input("Current password", type="password")
        n1 = st.text_input("New password", type="password")
        n2 = st.text_input("Confirm new password", type="password")
        ok = st.form_submit_button("Update password", type="primary")
    if ok:
        if not check_login(S.user, old): st.error("Current password is incorrect.")
        elif len(n1) < 6: st.error("New password must be at least 6 characters.")
        elif n1 != n2: st.error("New passwords do not match.")
        else:
            u = get_users()
            u[S.user] = new_user(n1, u[S.user].get('role', 'user'))
            jsave(USERS_F, u)
            st.success("Password updated.")
    H('<div class="sec">🎛️ Preferences</div>')
    S.def_sr = st.toggle("Enable SRGAN enhancement by default", value=S.def_sr)
    if st.button("Clear cached search result"):
        S.pop('res', None); S.pop('res_key', None); st.toast("Cache cleared", icon="🧹")

def page_admin():
    if S.role != 'admin':
        st.error("Admin access only."); return
    users = get_users(); hist = jload(HIST_F, [])
    counters([("Total users", len(users), "", 0, ""), ("Total searches", len(hist), "", 0, ""),
              ("SRGAN runs", sum(1 for h in hist if h.get('enhanced')), "", 0, ""),
              ("Avg seconds", float(np.mean([h['secs'] for h in hist if 'secs' in h])) if hist else 0.0, "s", 1, "")])
    H('<div class="sec">👥 Users</div>')
    H(html_table(["Username", "Role", "Created"], [[k, v.get('role', 'user'), v.get('created', '-')] for k, v in users.items()]))
    H('<div class="sec">📋 Recent platform activity</div>')
    H(html_table(["User", "Time", "Category", "Style", "Colour", "SRGAN", "Seconds"],
                 [[h.get('user', '-'), h['time'], h['category'], h['style'], h['colour'],
                   'Yes' if h['enhanced'] else 'No', h.get('secs', '')] for h in hist[::-1][:50]]))

def main():
    inject_css()
    if not S.auth:
        login_page(); footer(); return
    sidebar()
    title, sub = PAGES.get(S.page, PAGES['Home'])
    header(title, sub)
    {'Home': page_home, 'Style Search': page_search, 'My Wardrobe': page_wardrobe,
     'Model Insights': page_insights, 'About': page_about, 'Settings': page_settings,
     'Admin Panel': page_admin}.get(S.page, page_home)()
    footer()

main()
