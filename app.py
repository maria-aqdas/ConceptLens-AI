"""
app.py - ConceptLens AI: Zero-API Interactive Study & Viva Simulator
Run with:  python -m streamlit run app.py

All intelligence lives in nlp_engine.py (TF-IDF + cosine similarity, 100% local).
This file handles the UI, themes, browser-native voice (Web Speech API), session state,
Plotly analytics and the study-session export.

ZERO external APIs: no keys, no quotas.  Voice playback / dictation run inside the user's own
browser (speechSynthesis / SpeechRecognition) and degrade gracefully when unsupported.
"""
from __future__ import annotations

import hashlib
import html
import inspect
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from nlp_engine import (
    MIN_WORDS,
    StudyEngine,
    clean_terms,
    compact_number,
    confidence_label,
    decode_bytes,
    extract_pdf_text,
    highlight_html,
    latest_attempts,
    smart_title,
    speakable,
)

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="ConceptLens AI", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")

EMERALD, AMBER, ROSE = "#10B981", "#F59E0B", "#EF4444"
STATUS_COLORS = {"Mastered": EMERALD, "Needs Practice": AMBER, "Weak": ROSE}

SRC_SAMPLE = "🚀 Load Sample Notes (1-Click Demo)"
SRC_UPLOAD = "📄 Upload PDF / TXT"
SRC_PASTE = "✍️ Paste Study Notes"

# --------------------------------------------------------------------------- #
# Themes
# --------------------------------------------------------------------------- #
THEMES = {
    "🌈 Vibrant": {
        "bg": "linear-gradient(135deg,#FFF3E0 0%,#FFE4F1 35%,#EDE4FF 70%,#DDF1FF 100%)",
        "sidebar": "linear-gradient(180deg,rgba(255,255,255,.93),rgba(255,236,247,.93))",
        "surface": "rgba(255,255,255,.82)", "solid": "#FFFFFF", "input": "#FFFFFF",
        "border": "rgba(124,58,237,.22)", "text": "#241B3D", "muted": "#6B5F86",
        "accent": "#7C3AED", "accent2": "#EC4899", "accent3": "#F97316",
        "glow": "rgba(236,72,153,.30)", "shadow": "0 8px 26px rgba(124,58,237,.12)",
        "hover": "rgba(124,58,237,.10)", "mark": "rgba(250,204,21,.50)",
        "hit": "rgba(16,185,129,.24)", "miss": "rgba(244,63,94,.22)", "grid": "rgba(124,58,237,.14)",
    },
    "☀️ Light": {
        "bg": "linear-gradient(135deg,#F8FAFC 0%,#EEF2FF 55%,#ECFEFF 100%)",
        "sidebar": "linear-gradient(180deg,#FFFFFF,#F1F5F9)",
        "surface": "rgba(255,255,255,.92)", "solid": "#FFFFFF", "input": "#FFFFFF",
        "border": "rgba(79,70,229,.20)", "text": "#0F172A", "muted": "#64748B",
        "accent": "#4F46E5", "accent2": "#0EA5E9", "accent3": "#14B8A6",
        "glow": "rgba(79,70,229,.25)", "shadow": "0 6px 22px rgba(15,23,42,.08)",
        "hover": "rgba(79,70,229,.08)", "mark": "rgba(250,204,21,.50)",
        "hit": "rgba(16,185,129,.22)", "miss": "rgba(244,63,94,.18)", "grid": "rgba(100,116,139,.18)",
    },
    "🌙 Dark": {
        "bg": "linear-gradient(135deg,#0B1020 0%,#161033 55%,#1F0F2E 100%)",
        "sidebar": "linear-gradient(180deg,#0F1530,#150F2B)",
        "surface": "rgba(255,255,255,.06)", "solid": "#1B1740", "input": "#141233",
        "border": "rgba(167,139,250,.28)", "text": "#ECEBFF", "muted": "#A9A5CF",
        "accent": "#A78BFA", "accent2": "#F472B6", "accent3": "#FB923C",
        "glow": "rgba(167,139,250,.38)", "shadow": "0 10px 30px rgba(0,0,0,.45)",
        "hover": "rgba(167,139,250,.16)", "mark": "rgba(250,204,21,.32)",
        "hit": "rgba(16,185,129,.32)", "miss": "rgba(244,63,94,.32)", "grid": "rgba(167,139,250,.18)",
    },
}
DEFAULT_THEME = "🌈 Vibrant"

CSS_STATIC = """
html,body,.stApp{font-family:"Inter","Segoe UI",system-ui,-apple-system,Helvetica,Arial,sans-serif;}
.stApp{background:var(--bg);background-attachment:fixed;}
[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1240px;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stSidebar"]{background:var(--sidebar);border-right:1px solid var(--border);}
[data-testid="stSidebar"] .block-container{padding-top:1rem;}
.stApp,.stApp p,.stApp li,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp h6,
.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"] p,
.stApp summary,.stApp summary p{color:var(--text)!important;}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p,.stApp small{color:var(--muted)!important;}
.stApp h1,.stApp h2,.stApp h3{letter-spacing:-.01em;font-weight:800;}

/* ---------- animations ---------- */
@keyframes rise{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:none;}}
@keyframes pop{0%{opacity:0;transform:scale(.92);}60%{transform:scale(1.03);}100%{opacity:1;transform:scale(1);}}
@keyframes flow{0%{background-position:0% 50%;}50%{background-position:100% 50%;}100%{background-position:0% 50%;}}
@keyframes glowpulse{0%,100%{box-shadow:0 0 0 0 var(--glow);}50%{box-shadow:0 0 0 8px transparent;}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}

/* ---------- hero ---------- */
.cl-hero{position:relative;overflow:hidden;border-radius:26px;padding:26px 30px;margin:0 0 1.2rem 0;color:#fff;
  background:var(--grad);background-size:200% 200%;animation:flow 14s ease infinite,rise .5s ease both;
  box-shadow:0 18px 44px var(--glow);}
.cl-hero:before,.cl-hero:after{content:"";position:absolute;border-radius:50%;background:rgba(255,255,255,.16);}
.cl-hero:before{width:230px;height:230px;right:-60px;top:-95px;}
.cl-hero:after{width:150px;height:150px;right:130px;bottom:-85px;background:rgba(255,255,255,.12);}
.cl-hero *{color:#fff!important;position:relative;z-index:1;}
.cl-eyebrow-w{font-size:.74rem;text-transform:uppercase;letter-spacing:.16em;font-weight:800;opacity:.9;}
.cl-hero-title{font-size:2.05rem;font-weight:900;letter-spacing:-.02em;line-height:1.18;margin:.25rem 0 .35rem 0;}
.cl-hero-sub{font-size:1rem;opacity:.95;margin-bottom:.8rem;max-width:760px;}
.cl-hchip{display:inline-block;background:rgba(255,255,255,.22);border:1px solid rgba(255,255,255,.35);
  border-radius:999px;padding:4px 13px;margin:3px 8px 3px 0;font-size:.82rem;font-weight:700;backdrop-filter:blur(4px);}

/* ---------- brand / eyebrow ---------- */
.cl-logo{font-size:1.5rem;font-weight:900;letter-spacing:-.02em;background:var(--grad);-webkit-background-clip:text;
  background-clip:text;-webkit-text-fill-color:transparent;color:transparent;margin-bottom:0;}
.cl-sub{color:var(--muted);font-size:.85rem;margin-top:-2px;margin-bottom:.6rem;}
.cl-eyebrow{font-size:.74rem;text-transform:uppercase;letter-spacing:.13em;color:var(--muted);font-weight:800;margin:.5rem 0 .25rem 0;}

/* ---------- stat cards (sidebar + KPI) - never truncated ---------- */
.cl-stats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:.3rem 0 .5rem 0;}
.cl-stat{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:11px 13px;
  box-shadow:var(--shadow);transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease;animation:rise .45s ease both;}
.cl-stat:hover{transform:translateY(-3px);border-color:var(--accent);box-shadow:0 12px 26px var(--glow);}
.cl-stat .v{font-size:1.5rem;font-weight:900;line-height:1.1;white-space:nowrap;overflow:visible;
  background:var(--grad);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;color:transparent;}
.cl-stat .l{font-size:.7rem;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);font-weight:800;margin-top:4px;
  white-space:normal;line-height:1.25;}
.cl-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:.2rem 0 1.1rem 0;}
.cl-kpi{display:flex;gap:14px;align-items:center;background:var(--surface);border:1px solid var(--border);
  border-radius:20px;padding:15px 18px;box-shadow:var(--shadow);transition:transform .22s ease,box-shadow .22s ease,border-color .22s;
  animation:rise .5s ease both;}
.cl-kpi:hover{transform:translateY(-4px);box-shadow:0 16px 34px var(--glow);border-color:var(--accent);}
.cl-kpi .ic{font-size:1.7rem;width:50px;height:50px;border-radius:16px;display:flex;align-items:center;justify-content:center;
  background:var(--hover);flex:0 0 auto;}
.cl-kpi .v{font-size:1.65rem;font-weight:900;line-height:1.1;overflow-wrap:anywhere;}
.cl-kpi .v.sm{font-size:1.15rem;}
.cl-kpi .l{font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:800;margin-top:3px;}

/* ---------- keyed cards (st.container(key="card-...")) ---------- */
[class*="st-key-card-"]{background:var(--surface);border:1px solid var(--border);border-radius:22px;
  padding:1.1rem 1.3rem;box-shadow:var(--shadow);backdrop-filter:blur(8px);
  transition:transform .25s ease,box-shadow .25s ease,border-color .25s ease;animation:rise .5s ease both;}
[class*="st-key-card-"]:hover{transform:translateY(-2px);box-shadow:0 16px 36px var(--glow);border-color:var(--accent);}
[class*="st-key-card-fb"]{animation:pop .5s ease both;}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:20px;}

/* ---------- typography blocks ---------- */
.cl-callout{background:var(--hover);border-left:6px solid var(--accent);border-radius:16px;padding:14px 20px;margin:.2rem 0 .4rem 0;}
.cl-callout li{margin-bottom:.45rem;line-height:1.6;}
.cl-term{font-size:1.2rem;font-weight:900;margin-bottom:.35rem;background:var(--grad);-webkit-background-clip:text;
  background-clip:text;-webkit-text-fill-color:transparent;color:transparent;display:inline-block;}
.cl-rank{display:inline-block;font-size:.72rem;font-weight:800;border-radius:8px;padding:2px 8px;margin-right:8px;
  background:var(--hover);color:var(--accent);vertical-align:middle;-webkit-text-fill-color:var(--accent);}
.cl-def{line-height:1.65;font-size:.96rem;}
.cl-meta{color:var(--muted);font-size:.78rem;margin-top:.55rem;}
.cl-qtext{font-size:1.28rem;font-weight:700;line-height:1.55;margin-top:.55rem;}
.cl-pill{display:inline-block;background:var(--grad);color:#fff;border-radius:999px;padding:4px 14px;font-size:.76rem;
  font-weight:800;letter-spacing:.04em;}
.cl-badge{display:inline-block;color:#fff;border-radius:999px;padding:5px 15px;font-weight:800;font-size:.85rem;
  box-shadow:0 4px 12px rgba(0,0,0,.15);margin:2px 6px 2px 0;transition:transform .15s ease;}
.cl-badge:hover{transform:scale(1.05);}
.cl-score{font-size:3rem;font-weight:900;line-height:1;}
.cl-chip{display:inline-block;border-radius:999px;padding:4px 13px;margin:3px 6px 3px 0;font-size:.82rem;font-weight:700;
  transition:transform .15s ease;}
.cl-chip:hover{transform:translateY(-2px) scale(1.04);}
.cl-chip-miss{background:rgba(239,68,68,.14);color:#E11D48;border:1px solid rgba(239,68,68,.40);}
.cl-chip-hit{background:rgba(16,185,129,.14);color:#059669;border:1px solid rgba(16,185,129,.40);}
.cl-chip-info{background:var(--hover);color:var(--accent);border:1px solid var(--border);}
.cl-passage,.cl-ans{line-height:1.75;}
.cl-passage mark,.cl-ans mark,.cl-quote mark{background:var(--mark);color:inherit;border-radius:6px;padding:0 4px;font-weight:700;}
mark.hit{background:var(--hit)!important;}
mark.miss{background:var(--miss)!important;}
.cl-keysent{background:linear-gradient(transparent 58%,var(--mark) 58%);font-weight:600;}
.cl-quote{border-left:5px solid var(--accent3);padding:10px 16px;margin:.4rem 0 .8rem 0;background:var(--hover);
  border-radius:10px;line-height:1.65;}
.cl-answer{border-left:5px solid var(--accent2);padding:12px 18px;background:var(--hover);border-radius:14px;
  font-size:1.05rem;line-height:1.7;margin:.4rem 0 .6rem 0;}
.cl-bar{height:12px;background:var(--hover);border-radius:999px;overflow:hidden;margin:.6rem 0 .4rem 0;}
.cl-bar>div{height:100%;border-radius:999px;transition:width .8s ease;}
.cl-feats{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px;margin:.4rem 0 1rem 0;}
.cl-feat{background:var(--surface);border:1px solid var(--border);border-radius:22px;padding:20px;box-shadow:var(--shadow);
  transition:transform .25s ease,box-shadow .25s ease;animation:rise .55s ease both;}
.cl-feat:hover{transform:translateY(-5px) rotate(-.4deg);box-shadow:0 18px 38px var(--glow);}
.cl-feat .e{font-size:2rem;}.cl-feat .t{font-weight:900;font-size:1.1rem;margin:.3rem 0;}
.cl-feat .d{color:var(--muted);line-height:1.55;font-size:.93rem;}

/* ---------- tabs (single line, readable in every theme) ---------- */
.stTabs [data-baseweb="tab-list"]{gap:4px;background:var(--surface);border:1px solid var(--border);border-radius:999px;
  padding:6px;box-shadow:var(--shadow);flex-wrap:nowrap;overflow:hidden;}
.stTabs [data-baseweb="tab"]{flex:1 1 0;justify-content:center;white-space:nowrap;border-radius:999px;padding:.5rem .5rem;
  height:auto;font-weight:800;background:transparent;transition:all .2s ease;}
.stTabs [data-baseweb="tab"],.stTabs [data-baseweb="tab"] *{color:var(--muted)!important;font-weight:800;white-space:nowrap;}
.stTabs [data-baseweb="tab"]:hover{background:var(--hover);transform:translateY(-1px);}
.stTabs [data-baseweb="tab"]:hover *{color:var(--accent)!important;}
.stTabs [data-baseweb="tab"][aria-selected="true"]{background:var(--grad)!important;box-shadow:0 6px 18px var(--glow);}
.stTabs [data-baseweb="tab"][aria-selected="true"],.stTabs [data-baseweb="tab"][aria-selected="true"] *{color:#fff!important;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none;}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.1rem;}

/* ---------- buttons: text colour is forced on the label children too (Streamlit nests <p> inside markdown containers) ---------- */
.stApp .stButton>button,.stApp .stDownloadButton>button,.stApp [data-testid="stFormSubmitButton"]>button,
.stApp button[data-testid*="pills"]{border-radius:14px;font-weight:800;border:1.5px solid var(--border);background:var(--solid);
  color:var(--text);transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease,background .18s ease;
  box-shadow:0 2px 8px rgba(0,0,0,.06);}
.stApp .stButton>button *,.stApp .stDownloadButton>button *,.stApp [data-testid="stFormSubmitButton"]>button *,
.stApp button[data-testid*="pills"] *{color:var(--text)!important;font-weight:800;}
.stApp .stButton>button:hover,.stApp .stDownloadButton>button:hover,.stApp [data-testid="stFormSubmitButton"]>button:hover,
.stApp button[data-testid*="pills"]:hover{transform:translateY(-2px);border-color:var(--accent);background:var(--hover);
  box-shadow:0 10px 22px var(--glow);}
.stApp .stButton>button:active,.stApp .stDownloadButton>button:active,.stApp button[data-testid*="pills"]:active{transform:scale(.96);}
.stApp button[data-testid*="pills"]{border-radius:999px;padding:.25rem .95rem;}
/* selected chip + primary action: rich gradient with white text */
.stApp button[data-testid*="pillsActive"],.stApp button[data-testid*="primary"],.stApp button[kind="primary"]{
  background:var(--grad)!important;border:none!important;color:#fff!important;box-shadow:0 8px 20px var(--glow);}
.stApp button[data-testid*="pillsActive"] *,.stApp button[data-testid*="primary"] *,.stApp button[kind="primary"] *{color:#fff!important;}
.stApp button[data-testid*="pillsActive"]:hover,.stApp button[data-testid*="primary"]:hover,.stApp button[kind="primary"]:hover{
  filter:brightness(1.08);background:var(--grad)!important;}

/* ---------- inputs ---------- */
.stApp .stTextInput input,.stApp .stTextArea textarea,.stApp [data-baseweb="input"],.stApp [data-baseweb="textarea"],
.stApp [data-baseweb="select"]>div{background:var(--input)!important;color:var(--text)!important;border-radius:14px!important;
  border-color:var(--border)!important;}
.stApp .stTextInput input::placeholder,.stApp .stTextArea textarea::placeholder{color:var(--muted)!important;opacity:.85;}
.stApp .stTextInput input:focus,.stApp .stTextArea textarea:focus{box-shadow:0 0 0 3px var(--glow)!important;}
.stApp [data-baseweb="select"] *{color:var(--text)!important;}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] div[role="listbox"]{background:var(--solid)!important;}
div[data-baseweb="popover"] li,div[data-baseweb="popover"] li *{color:var(--text)!important;}
div[data-baseweb="popover"] li:hover{background:var(--hover)!important;}
[data-testid="stFileUploaderDropzone"]{background:var(--surface)!important;border:2px dashed var(--accent)!important;border-radius:18px!important;}
[data-testid="stFileUploaderDropzone"] *{color:var(--text)!important;}
[data-testid="stFileUploaderDropzone"] button{background:var(--solid)!important;border:1px solid var(--border)!important;border-radius:12px!important;}
/* once a file is attached, hide the extra drop-zone / "+" add-file control and pagination under it */
[data-testid="stSidebar"] [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) [data-testid="stFileUploaderDropzone"],
[data-testid="stSidebar"] [data-testid="stFileUploader"]:has([data-testid="stUploadedFile"]) [data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderPagination"]{display:none!important;}
[data-testid="stExpander"] details{border:1px solid var(--border)!important;border-radius:18px!important;background:var(--surface)!important;
  transition:box-shadow .2s ease;}
[data-testid="stExpander"] details:hover{box-shadow:0 8px 22px var(--glow);}
[data-testid="stAlert"]{border-radius:16px!important;border:1px solid var(--border)!important;background:var(--surface)!important;}
[data-testid="stAlert"] *{color:var(--text)!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--accent)!important;}
[data-testid="stDataFrame"]{border-radius:16px;overflow:hidden;border:1px solid var(--border);}
::-webkit-scrollbar{width:10px;height:10px;}::-webkit-scrollbar-thumb{background:var(--accent);border-radius:10px;opacity:.6;}
"""


def theme_css(T: dict) -> str:
    grad = f"linear-gradient(120deg,{T['accent']},{T['accent2']},{T['accent3']})"
    pairs = {**T, "grad": grad}
    root = ":root{" + ";".join(f"--{k}:{v}" for k, v in pairs.items()) + "}"
    # Minify: markdown HTML blocks must not contain blank lines or indented lines.
    css = "".join(line.strip() for line in CSS_STATIC.splitlines() if line.strip())
    return f"<style>{root}{css}</style>"


# --------------------------------------------------------------------------- #
# Browser-native voice components (Web Speech API - zero API keys)
# --------------------------------------------------------------------------- #
TTS_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:transparent;font-family:"Segoe UI",system-ui,-apple-system,Helvetica,Arial,sans-serif;overflow:hidden}
.row{display:flex;align-items:center;gap:10px;height:44px}
button{cursor:pointer;border:1.5px solid __A1__;border-radius:999px;padding:8px 18px;font-weight:800;font-size:14px;color:__A1__;
 background:transparent;transition:transform .15s ease,background .15s ease}
button:hover{transform:translateY(-1px);background:__HOVER__}
button:active{transform:scale(.95)}
button.on{color:#DC2626;border-color:#DC2626}
.eq{display:none;align-items:flex-end;gap:3px;height:18px}
.eq i{display:block;width:4px;background:__A1__;border-radius:2px;animation:b .9s infinite ease-in-out}
.eq i:nth-child(2){animation-delay:.15s}.eq i:nth-child(3){animation-delay:.3s}.eq i:nth-child(4){animation-delay:.45s}
@keyframes b{0%,100%{height:4px}50%{height:18px}}
.speaking .eq{display:flex}
#msg{font-size:12.5px;color:__MUTED__;line-height:1.3}
</style></head><body>
<div class="row" id="row"><button id="btn" type="button">🔊 Listen</button><span class="eq"><i></i><i></i><i></i><i></i></span><span id="msg"></span></div>
<script>
(function(){
  var TEXT=__TEXT__, RATE=__RATE__;
  var btn=document.getElementById('btn'), msg=document.getElementById('msg'), row=document.getElementById('row');
  var W=window;
  try{ if(window.parent && window.parent.speechSynthesis){ void window.parent.document.title; W=window.parent; } }catch(e){ W=window; }
  function copyText(){
    try{ if(navigator.clipboard && navigator.clipboard.writeText){ navigator.clipboard.writeText(TEXT); msg.textContent='Copied to clipboard.'; return; } }catch(e){}
    try{ var t=document.createElement('textarea'); t.value=TEXT; document.body.appendChild(t); t.select(); document.execCommand('copy'); document.body.removeChild(t); msg.textContent='Copied to clipboard.'; }
    catch(e2){ msg.textContent='Copy is not available here.'; }
  }
  if(!('speechSynthesis' in W) || typeof W.SpeechSynthesisUtterance==='undefined'){
    btn.textContent='📋 Copy text'; btn.onclick=copyText;
    msg.textContent='Voice playback is not supported in this browser (try Chrome, Edge or Safari).';
    return;
  }
  var synth=W.speechSynthesis, speaking=false, token=0;
  try{ synth.getVoices(); }catch(e){}
  function chunks(t){
    var parts=t.match(/[^.!?;:]+[.!?;:]*\\s*/g)||[t], out=[], cur='';
    for(var i=0;i<parts.length;i++){
      if((cur+parts[i]).length>170 && cur){ out.push(cur.trim()); cur=''; }
      cur+=parts[i];
      while(cur.length>220){ var cut=cur.lastIndexOf(' ',200); if(cut<50) cut=200; out.push(cur.slice(0,cut).trim()); cur=cur.slice(cut); }
    }
    if(cur.trim()) out.push(cur.trim());
    return out;
  }
  function pickVoice(){
    var vs=[]; try{ vs=synth.getVoices()||[]; }catch(e){}
    var en=vs.filter(function(v){ return /^en/i.test(v.lang); });
    if(!en.length) return null;
    var good=en.filter(function(v){ return /natural|neural|google|samantha|aria|jenny|zira|daniel/i.test(v.name); });
    return (good[0]||en.filter(function(v){return v.default;})[0]||en[0]);
  }
  function ui(on){
    speaking=on; btn.textContent=on?'⏹ Stop':'🔊 Listen';
    btn.className=on?'on':''; row.className=on?'row speaking':'row';
  }
  function start(){
    token++; var my=token; try{ synth.cancel(); }catch(e){}
    var parts=chunks(TEXT), i=0; ui(true); msg.textContent='';
    function next(){
      if(my!==token) return;
      if(i>=parts.length){ ui(false); return; }
      var u=new W.SpeechSynthesisUtterance(parts[i++]); u.rate=RATE;
      var v=pickVoice(); if(v){ u.voice=v; u.lang=v.lang; }
      u.onend=next;
      u.onerror=function(ev){
        if(my!==token) return;
        ui(false);
        if(ev && ev.error && ev.error!=='interrupted' && ev.error!=='canceled'){ msg.textContent='Voice playback failed ('+ev.error+').'; }
      };
      try{ synth.speak(u); }catch(e){ ui(false); msg.textContent='Voice playback failed.'; }
    }
    setTimeout(next,60);
  }
  function stop(){ token++; try{ synth.cancel(); }catch(e){} ui(false); }
  btn.onclick=function(){ if(speaking){ stop(); } else { start(); } };
  window.addEventListener('pagehide',function(){ if(speaking){ try{ synth.cancel(); }catch(e){} } });
})();
</script></body></html>"""

DICTATE_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:transparent;font-family:"Segoe UI",system-ui,-apple-system,Helvetica,Arial,sans-serif;overflow:hidden}
.row{display:flex;align-items:center;gap:10px;height:44px;flex-wrap:nowrap}
button{cursor:pointer;border:1.5px solid __A1__;border-radius:999px;padding:8px 18px;font-weight:800;font-size:14px;color:__A1__;
 white-space:nowrap;background:transparent;transition:transform .15s ease,background .15s ease}
button:hover{transform:translateY(-1px);background:__HOVER__}button:active{transform:scale(.95)}
button:disabled{opacity:.55;cursor:not-allowed;transform:none}
button.on{color:#DC2626;border-color:#DC2626;animation:pulse 1.2s infinite}
button.ghost{padding:6px 14px;font-size:13px}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.5)}50%{box-shadow:0 0 0 9px rgba(239,68,68,0)}}
select{border-radius:999px;border:1px solid __A1__;background:transparent;color:__TXT__;padding:7px 10px;font-weight:700;font-size:13px}
select option{color:#111}
#msg,#prev{font-size:12.5px;line-height:1.35;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;height:18px}
#msg{color:__MUTED__}#prev{color:__TXT__;font-style:italic}
</style></head><body>
<div class="row"><button id="btn" type="button">🎙 Start dictation</button>
<select id="lang" title="Dictation language"><option value="en-US">English (US)</option><option value="en-GB">English (UK)</option>
<option value="en-IN">English (India)</option><option value="en-AU">English (AU)</option><option value="ur-PK">Urdu (Pakistan)</option>
<option value="hi-IN">Hindi</option><option value="ar-SA">Arabic</option><option value="es-ES">Spanish</option>
<option value="fr-FR">French</option><option value="de-DE">German</option></select>
<button id="copy" class="ghost" type="button" style="display:none">📋 Copy transcript</button></div>
<div id="msg"></div><div id="prev"></div>
<script>
(function(){
  var LABEL=__LABEL__, TAG=__TAG__, MODE=__MODE__;
  var btn=document.getElementById('btn'), msg=document.getElementById('msg'), sel=document.getElementById('lang'),
      prev=document.getElementById('prev'), copyb=document.getElementById('copy');
  var SR=window.SpeechRecognition||window.webkitSpeechRecognition;
  sel.value='en-US';   // study PDFs are English: always start dictation in English (US)
  if(!SR){
    btn.disabled=true; btn.textContent='🎙 Dictation unavailable'; sel.style.display='none';
    msg.textContent='Voice dictation is not supported in this browser (try Chrome, Edge or Safari). Typing works as usual.';
    return;
  }
  var rec=null, listening=false, finalText='', lastInterim='', base='';
  function findTarget(){
    try{
      var d=window.parent.document, els=d.querySelectorAll(TAG), i, lab;
      for(i=0;i<els.length;i++){ lab=els[i].getAttribute('aria-label')||''; if(lab===LABEL) return els[i]; }
      for(i=0;i<els.length;i++){ lab=els[i].getAttribute('aria-label')||''; if(lab.indexOf(LABEL)===0) return els[i]; }
    }catch(e){}
    return null;
  }
  function write(text){
    var el=findTarget(); if(!el) return false;
    try{
      var P=window.parent, proto=(TAG==='textarea')?P.HTMLTextAreaElement.prototype:P.HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto,'value').set.call(el,text);
      el.dispatchEvent(new P.Event('input',{bubbles:true})); return true;
    }catch(e){ return false; }
  }
  function commit(){ var el=findTarget(); if(!el) return; try{ el.focus({preventScroll:true}); el.blur(); }catch(e){} }
  function copyText(t){
    try{ if(navigator.clipboard&&navigator.clipboard.writeText){ navigator.clipboard.writeText(t); msg.textContent='Transcript copied - paste it into the box.'; return; } }catch(e){}
    try{ var x=document.createElement('textarea'); x.value=t; document.body.appendChild(x); x.select(); document.execCommand('copy'); document.body.removeChild(x); msg.textContent='Transcript copied - paste it into the box.'; }catch(e2){}
  }
  function ui(on){ listening=on; btn.textContent=on?'⏹ Stop dictation':'🎙 Start dictation'; btn.className=on?'on':''; sel.disabled=on; }
  function start(){
    finalText=''; lastInterim=''; prev.textContent=''; copyb.style.display='none';
    var el=findTarget(); base=(MODE==='append'&&el)?(el.value||''):'';
    if(base && !/\\s$/.test(base)) base+=' ';
    try{ rec=new SR(); }catch(e){ msg.textContent='Could not start the speech recognizer in this browser.'; return; }
    rec.lang=sel.value; rec.interimResults=true; rec.continuous=true; rec.maxAlternatives=1;
    rec.onstart=function(){ ui(true); msg.textContent='Listening... speak now. Click Stop when you are done.'; };
    rec.onresult=function(ev){
      var interim='';
      for(var i=ev.resultIndex;i<ev.results.length;i++){
        var r=ev.results[i];
        if(r.isFinal){ finalText+=r[0].transcript+' '; } else { interim+=r[0].transcript; }
      }
      lastInterim=interim; prev.textContent=(finalText+interim).trim();
      write(base+finalText+interim);
    };
    rec.onerror=function(ev){
      var e=ev&&ev.error, m='Dictation stopped ('+e+').';
      if(e==='not-allowed'||e==='service-not-allowed') m='Microphone access is blocked. Allow the microphone for this site (address-bar lock icon), then try again - or just type your answer.';
      else if(e==='no-speech') m='I did not hear anything - check your microphone and try again.';
      else if(e==='audio-capture') m='No microphone was found on this device. You can still type your answer.';
      else if(e==='network') m='This browser needs an internet connection for its built-in speech recognition.';
      else if(e==='aborted') return;
      msg.textContent=m;
    };
    rec.onend=function(){
      ui(false);
      var text=((finalText||'')+(lastInterim||'')).trim();
      if(text){
        var ok=write(base+text);
        commit();
        if(ok){ msg.textContent='Added to your answer. Review or edit it, then submit.'; }
        else { msg.textContent='Dictation worked, but this page cannot fill the box automatically.'; copyb.style.display='inline-block'; copyb.onclick=function(){ copyText(text); }; }
      } else if(!msg.textContent || /^Listening/.test(msg.textContent)){ msg.textContent='No speech captured. Try again.'; }
    };
    try{ rec.start(); }catch(e){ msg.textContent='Could not start dictation. Click the button once more.'; ui(false); }
  }
  function stop(){ try{ rec && rec.stop(); }catch(e){} }
  btn.onclick=function(){ if(listening){ stop(); } else { start(); } };
  window.addEventListener('pagehide',function(){ try{ rec && rec.abort(); }catch(e){} });
})();
</script></body></html>"""


def _js(value) -> str:
    """JSON-encode for safe embedding inside a <script> tag."""
    return json.dumps(value).replace("</", "<\\/")


def embed(page: str, height: int) -> None:
    """Render a small HTML+JS component. Uses st.iframe on new Streamlit, components.html on older ones."""
    if hasattr(st, "iframe"):
        try:
            st.iframe(page, height=height)
            return
        except Exception:
            pass
    try:
        import streamlit.components.v1 as components
        components.html(page, height=height)
    except Exception:
        st.caption("Voice controls are not available in this Streamlit build.")


def _theme_tokens(page: str, T: dict) -> str:
    return (page.replace("__A1__", T["accent"]).replace("__A2__", T["accent2"]).replace("__GLOW__", T["glow"])
            .replace("__MUTED__", T["muted"]).replace("__TXT__", T["text"]).replace("__HOVER__", T["hover"]))


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def stretch(fn) -> dict:
    """Return the 'full width' kwarg that this Streamlit version understands."""
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


def esc(text) -> str:
    return html.escape(str(text))


def md(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def card(key: str):
    """A keyed container styled as a rounded, glowing card (falls back to a bordered container)."""
    try:
        return st.container(key=f"card-{key}")
    except TypeError:
        return st.container(border=True)


def chips(words, kind: str) -> str:
    cls = {"miss": "cl-chip-miss", "hit": "cl-chip-hit"}.get(kind, "cl-chip-info")
    return "".join(f'<span class="cl-chip {cls}">{esc(w)}</span>' for w in words)


def badge(text: str, color: str) -> str:
    return f'<span class="cl-badge" style="background:{color}">{esc(text)}</span>'


def conf_badge(label: str, pct: int, color: str, noun: str = "confidence") -> str:
    return badge(f"● {label} {noun} · {pct}%", color)


def bar(pct: float, color: str) -> str:
    pct = max(0, min(100, pct))
    return f'<div class="cl-bar"><div style="width:{pct:.0f}%;background:{color}"></div></div>'


def score_color(score: float) -> str:
    return EMERALD if score >= 8 else AMBER if score >= 6 else ROSE


def status_of(score: float) -> str:
    return "Mastered" if score >= 8 else "Needs Practice" if score >= 6 else "Weak"


def stat_cards(items) -> None:
    """Compact stat grid for the sidebar. items = [(icon, label, display_value, exact_value)]."""
    cells = "".join(
        f'<div class="cl-stat" title="{esc(exact)}"><div class="v">{esc(val)}</div>'
        f'<div class="l">{icon} {esc(label)}</div></div>' for icon, label, val, exact in items)
    md(f'<div class="cl-stats">{cells}</div>')


def kpi_cards(items) -> None:
    """Large KPI cards. items = [(icon, label, value, small?)]."""
    cells = "".join(
        f'<div class="cl-kpi"><div class="ic">{icon}</div><div><div class="v{" sm" if small else ""}">{esc(val)}</div>'
        f'<div class="l">{esc(label)}</div></div></div>' for icon, label, val, small in items)
    md(f'<div class="cl-kpis">{cells}</div>')


def hero(eyebrow: str, title: str, subtitle: str = "", chip_list=()) -> None:
    chip_html = "".join(f'<span class="cl-hchip">{esc(c)}</span>' for c in chip_list)
    md(f'<div class="cl-hero"><div class="cl-eyebrow-w">{esc(eyebrow)}</div><div class="cl-hero-title">{esc(title)}</div>'
       f'<div class="cl-hero-sub">{esc(subtitle)}</div><div>{chip_html}</div></div>')


def chip_row(options, key: str):
    """Single-select quick-topic chips (st.pills where available, selectbox otherwise)."""
    if hasattr(st, "pills"):
        return st.pills("Quick topics", options, selection_mode="single", key=key, label_visibility="collapsed")
    choice = st.selectbox("Quick topics", ["All topics"] + list(options), key=key)
    return None if choice == "All topics" else choice


@st.cache_data(show_spinner="Reading file...")
def read_upload(name: str, data: bytes):
    """Return (text, error). Cached so big PDFs are parsed once, not on every rerun."""
    try:
        if name.lower().endswith(".pdf"):
            return extract_pdf_text(data), ""
        return decode_bytes(data), ""
    except ValueError as exc:
        return "", str(exc)
    except Exception as exc:  # never let a weird file crash the app
        return "", f"Could not read this file ({exc.__class__.__name__})."


@st.cache_resource(show_spinner="Analysing your notes locally...", max_entries=8)
def build_engine(text: str, title: str) -> StudyEngine:
    return StudyEngine(text, title)


def reset_session() -> None:
    st.session_state.viva_history = []
    st.session_state.last_result = {}
    st.session_state.qa_query = ""
    st.session_state.q_select = None
    st.session_state.concept_q = ""
    st.session_state.concept_chip = None if hasattr(st, "pills") else "All topics"
    st.session_state.qa_section = "All sections"
    st.session_state.jump_tab = None
    for key in [k for k in st.session_state.keys() if str(k).startswith("ans_")]:
        del st.session_state[key]


# --------------------------------------------------------------------------- #
# Session state defaults
# --------------------------------------------------------------------------- #
for _k, _v in {
    "doc_id": None, "viva_history": [], "last_result": {}, "qa_query": "", "q_select": None,
    "theme": DEFAULT_THEME, "voice_on": True, "voice_rate": 1.0,
    "concept_q": "", "concept_chip": None if hasattr(st, "pills") else "All topics",
    "qa_section": "All sections", "jump_tab": None,
}.items():
    st.session_state.setdefault(_k, _v)
if st.session_state.theme not in THEMES:
    st.session_state.theme = DEFAULT_THEME

# --------------------------------------------------------------------------- #
# Sidebar part 1 - brand, theme toggle, voice settings
# --------------------------------------------------------------------------- #
with st.sidebar:
    md('<div class="cl-logo">🎓 ConceptLens AI</div><div class="cl-sub">Study &amp; Viva Lab</div>')
    md('<div class="cl-eyebrow">🎨 Theme</div>')
    theme_name = st.radio("Theme", list(THEMES), key="theme", horizontal=True, label_visibility="collapsed")

T = THEMES[theme_name]
md(theme_css(T))

with st.sidebar:
    with st.expander("🔊 Voice settings", expanded=False):
        st.toggle("Enable voice (Listen / dictation)", key="voice_on",
                  help="Uses your browser's built-in speech engine - instant, with no server lag.")
        st.slider("Speaking speed", 0.6, 1.6, step=0.1, key="voice_rate",
                  help="Applies to every 🔊 Listen button.")
        st.caption("Listen works in Chrome, Edge, Safari and Firefox. Dictation works in Chrome, Edge and Safari.")

VOICE_ON = bool(st.session_state.voice_on)
VOICE_RATE = float(st.session_state.voice_rate)


def speak(text: str) -> None:
    """🔊 Listen / ⏹ Stop button using the browser's Web Speech API (no server, no keys)."""
    clean = speakable(text)
    if not VOICE_ON or not clean:
        return
    page = _theme_tokens(TTS_HTML, T).replace("__TEXT__", _js(clean)).replace("__RATE__", f"{VOICE_RATE:.2f}")
    embed(page, 48)


def dictation(label: str, tag: str = "textarea", mode: str = "append") -> None:
    """Microphone dictation that fills the Streamlit input whose aria-label == `label`."""
    if not VOICE_ON:
        return
    page = (_theme_tokens(DICTATE_HTML, T).replace("__LABEL__", _js(label)).replace("__TAG__", _js(tag))
            .replace("__MODE__", _js(mode)))
    embed(page, 92)


# --------------------------------------------------------------------------- #
# Sidebar part 2 - study material ingestion
# --------------------------------------------------------------------------- #
engine = None
load_error = ""
text, title_hint = "", ""

with st.sidebar:
    md('<div class="cl-eyebrow">📚 Study material</div>')
    source = st.radio("Input source", [SRC_SAMPLE, SRC_UPLOAD, SRC_PASTE], label_visibility="collapsed")

    if source == SRC_SAMPLE:
        sample_path = Path(__file__).parent / "sample_notes.txt"
        try:
            text = sample_path.read_text(encoding="utf-8")
        except OSError:
            load_error = "sample_notes.txt was not found next to app.py."
    elif source == SRC_UPLOAD:
        up = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])
        if up is not None:
            text, load_error = read_upload(up.name, up.getvalue())
            title_hint = smart_title(Path(up.name).stem)      # keeps course codes: "cs607_handout" -> "CS607 Handout"
    else:
        text = st.text_area("Paste your lecture notes", height=230, placeholder="Paste at least 50 words...")
        st.caption("Press Ctrl+Enter to apply.")

    if text.strip() and not load_error:
        engine = build_engine(text, title_hint)
        if not engine.ok:
            load_error = engine.problem
            engine = None

# ------- nothing usable yet -> friendly landing page -------
if engine is None:
    hero("ConceptLens AI", "Turn any notes into a viva-ready study lab",
         "A zero-API study lab: concepts, flashcards, a talking viva coach, grounded Q&A and readiness analytics - all offline.",
         ["🔊 Browser voice", "🎙 Voice dictation", "📊 Readiness analytics", "📥 Session export"])
    if load_error:
        st.error(load_error)
    else:
        st.info("👈 Choose a source in the sidebar - or start with **Load Sample Notes** for a one-click demo.")
    md('<div class="cl-feats">'
       '<div class="cl-feat"><div class="e">📝</div><div class="t">1. Add notes</div>'
       '<div class="d">Sample, PDF/TXT upload or paste. Everything is analysed locally.</div></div>'
       '<div class="cl-feat"><div class="e">🎤</div><div class="t">2. Practise out loud</div>'
       '<div class="d">Auto-generated viva questions you can listen to and answer by voice, graded instantly.</div></div>'
       '<div class="cl-feat"><div class="e">📈</div><div class="t">3. Track and export</div>'
       '<div class="d">Readiness analytics, a weak-topic action plan and a downloadable session report.</div></div></div>')
    st.caption(f"Minimum {MIN_WORDS} words of study material.")
    st.stop()

# Reset quiz state automatically when the document changes
doc_id = hashlib.md5(engine.text.encode("utf-8", "ignore")).hexdigest()[:10]
if st.session_state.doc_id != doc_id:
    reset_session()
    st.session_state.doc_id = doc_id

with st.sidebar:
    if engine.truncated:
        st.warning("Very large document - only the first part was analysed.")
    md('<div class="cl-eyebrow" style="margin-top:.8rem">📊 Document stats</div>')
    stt = engine.stats
    stat_cards([
        ("📝", "Words", compact_number(stt["words"]), f"{stt['words']:,} words"),
        ("🔤", "Sentences", compact_number(stt["sentences"]), f"{stt['sentences']:,} sentences"),
        ("⏱️", "Read time", f"{stt['read_minutes']} min", f"{stt['read_minutes']} minute read"),
        ("🧠", "Key concepts", compact_number(stt["concepts"]), f"{stt['concepts']} key concepts"),
    ])
    st.divider()
    st.button("🔄 Reset Session", on_click=reset_session, help="Clears quiz history and analytics.",
              **stretch(st.button))

# --------------------------------------------------------------------------- #
# Header + KPIs
# --------------------------------------------------------------------------- #
questions = engine.questions
history = st.session_state.viva_history
latest = latest_attempts(history)
readiness = (sum(r["score"] for r in latest) / len(latest) * 10) if latest else None

hero("Active document", engine.title,
     "A zero-API study lab: learn the concepts, rehearse the viva out loud and see exactly why every score was given.",
     [f"📝 {compact_number(stt['words'])} words", f"⏱️ {stt['read_minutes']} min read",
      f"🧠 {len(engine.concepts)} concepts", f"🎤 {len(questions)} viva questions"])
kpi_cards([
    ("🧠", "Concepts extracted", str(len(engine.concepts)), False),
    ("🎯", "Viva questions attempted", f"{len(latest)} / {len(questions)}", False),
    ("🚀", "Current readiness", f"{readiness:.0f}%" if readiness is not None else "Not Started", False),
])

JUMP_HTML = """<!doctype html><html><body><script>(function(){var L=__LABEL__,n=0;
var t=setInterval(function(){try{var tabs=window.parent.document.querySelectorAll('button[role="tab"]');
for(var i=0;i<tabs.length;i++){if((tabs[i].textContent||'').indexOf(L)>-1){tabs[i].click();clearInterval(t);return;}}}
catch(e){clearInterval(t);}if(++n>25)clearInterval(t);},150);})();</script></body></html>"""

if st.session_state.jump_tab:
    embed(JUMP_HTML.replace("__LABEL__", _js(st.session_state.jump_tab)), 1)
    st.session_state.jump_tab = None

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🧠 Concepts", "🎤 Viva Sim", "💬 Doc Q&A", "📊 Analytics", "📥 Export",
])

# =========================================================================== #
# TAB 1 - Summary + concept cards (search, chips, listen)
# =========================================================================== #
with tab1:
    summary_items = engine.summary(5)
    with card("summary"):
        head_l, head_r = st.columns([3, 1.2])
        head_l.subheader("✨ Executive Study Summary")
        with head_r:
            speak("Executive study summary. " + " ".join(summary_items))
        items = "".join(f"<li>{esc(s)}</li>" for s in summary_items)
        md(f'<div class="cl-callout"><ul style="margin:0;padding-left:1.2rem">{items}</ul></div>')

    st.write("")
    head_l, head_r = st.columns([3, 2])
    head_l.subheader("🔑 Key Concepts")
    flash = head_r.toggle("🃏 Flashcard mode (hide explanations until revealed)")

    # ---- quick search + topic chips ----
    def clear_concept_filters() -> None:
        st.session_state.concept_q = ""
        st.session_state.concept_chip = None if hasattr(st, "pills") else "All topics"

    f1, f2 = st.columns([3, 1])
    f1.text_input("🔎 Search concepts", key="concept_q", placeholder="Search a keyword, e.g. recall, curve, error...")
    f2.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    f2.button("✖ Clear filters", on_click=clear_concept_filters, **stretch(st.button))
    md('<div class="cl-eyebrow">Quick topics - click a chip to focus a concept</div>')
    chip_choice = chip_row(engine.topic_chips(12), key="concept_chip")

    shown = engine.filter_concepts(st.session_state.concept_q, chip_choice)
    filtered = bool(st.session_state.concept_q.strip() or chip_choice)
    if filtered:
        st.caption(f"Showing **{len(shown)}** of {len(engine.concepts)} concepts.")

    def practice(term: str) -> None:
        """Point the Viva tab at the question for this concept."""
        for n, qq in enumerate(engine.questions, 1):
            if qq["topic"] == term and qq["qtype"] == "Concept":
                st.session_state.q_select = f"Q{n} · {qq['qtype']} · {qq['topic']}"
                st.session_state.jump_tab = "Viva Sim"
                st.toast(f"Opening Viva Sim: {term}", icon="🎯")
                return
        st.toast("No dedicated viva question for this concept yet - try the Q&A tab!", icon="💡")

    if not engine.concepts:
        st.info("No standout concepts were detected. Try longer, more detailed notes.")
    elif not shown:
        st.warning("No concepts match your search. Try a shorter keyword or clear the filters.")
    for i in range(0, len(shown), 2):
        cols = st.columns(2)
        for col, c in zip(cols, shown[i:i + 2]):
            with col, card(f"concept-{c['rank']}"):
                tag = {"exact": "🎯 selected", "related": "🔗 related", "keyword": "🔎 match"}.get(c["match"], "")
                md(f'<span class="cl-rank">#{c["rank"]}</span><span class="cl-term">{esc(c["term"])}</span>'
                   + (f' <span class="cl-chip cl-chip-info">{tag}</span>' if tag else ""))
                definition_html = (highlight_html(c["definition"], st.session_state.concept_q)
                                   if st.session_state.concept_q.strip() else esc(c["definition"]))
                body = f'<div class="cl-def cl-passage">{definition_html}</div>'
                if flash:
                    with st.expander("Reveal explanation"):
                        md(body)
                        speak(f"{c['term']}. {c['definition']}")
                else:
                    md(body)
                    speak(f"{c['term']}. {c['definition']}")
                md(f'<div class="cl-meta">Mentioned {c["count"]}x in your notes</div>')
                st.button("🎯 Quiz me on this", key=f"quiz_{c['rank']}", on_click=practice, args=(c["term"],))

    st.write("")
    ex1, ex2 = st.columns([1, 1])
    with ex1:
        st.download_button("⬇️ Download Study Sheet (.md)", data=engine.study_sheet_markdown(),
                           file_name="conceptlens_study_sheet.md", mime="text/markdown")
    with ex2:
        if shown:
            speak("Key concepts. " + " ".join(f"{c['term']}. {c['definition']}" for c in shown[:6]))

# =========================================================================== #
# TAB 2 - Viva simulator
# =========================================================================== #
def feedback_speech(q: dict, res: dict) -> str:
    parts = [f"You scored {res['score']:.1f} out of 10. {res['verdict']}."]
    if res["matched"]:
        parts.append("You covered " + ", ".join(res["matched"][:5]) + ".")
    if res["missing"]:
        parts.append("You missed these key terms: " + ", ".join(res["missing"][:6]) + ".")
    else:
        parts.append("You covered every key term. Great work.")
    parts.append(f"Grading confidence is {res['confidence_label'].lower()}.")
    return " ".join(parts)


with tab2:
    if not questions:
        st.info("Not enough content to generate viva questions yet. Add more detailed notes.")
    else:
        labels = [f"Q{i + 1} · {q['qtype']} · {q['topic']}" for i, q in enumerate(questions)]
        if st.session_state.q_select not in labels:
            st.session_state.q_select = labels[0]

        def next_question() -> None:
            cur = labels.index(st.session_state.q_select)
            st.session_state.q_select = labels[(cur + 1) % len(labels)]

        def prev_question() -> None:
            cur = labels.index(st.session_state.q_select)
            st.session_state.q_select = labels[(cur - 1) % len(labels)]

        sel_col, prev_col, btn_col = st.columns([4, 1.2, 1.4])
        sel_col.selectbox("Jump to question", labels, key="q_select")
        prev_col.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        prev_col.button("⬅️ Previous", on_click=prev_question, **stretch(st.button))
        btn_col.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        btn_col.button("Next Question ➡️", on_click=next_question, **stretch(st.button))

        qi = labels.index(st.session_state.q_select)
        q = questions[qi]
        tries = sum(1 for r in history if r["qid"] == q["id"])
        with card(f"question-{q['id']}"):
            md(f'<span class="cl-pill">Question {qi + 1} of {len(questions)} · {esc(q["qtype"])}</span>'
               + (f' <span class="cl-chip cl-chip-info">{tries} attempt{"s" if tries != 1 else ""}</span>' if tries else "")
               + f'<div class="cl-qtext">{esc(q["question"])}</div>')
            speak("Question. " + q["question"])

        with st.expander("💡 Show Hint"):
            hint = engine.hint(q)
            md(f'<div class="cl-def">{esc(hint["clue"])}</div>')
            if hint["terms"]:
                md("<b>Think about:</b> " + chips(hint["terms"], "info"))
            st.caption("The hint points you in the right direction without giving the full answer away.")

        md('<div class="cl-eyebrow">🎙 Prefer to speak? Dictate your answer, or just type below</div>')
        dictation("Your viva answer", "textarea", "append")
        answer = st.text_area("Your viva answer", key=f"ans_{doc_id}_{q['id']}", height=170,
                              placeholder="Type or dictate your answer in your own words, as you would say it in the viva...")
        st.caption("Dictation starts in English (US) and uses your browser's built-in speech recognition - "
                   "ConceptLens never uploads audio.")

        if st.button("✅ Submit & Grade Answer", type="primary"):
            if not answer.strip():
                st.warning("Please write (or dictate) an answer first.")
            else:
                res = engine.grade(answer, q)
                res["answer"] = answer.strip()
                st.session_state.last_result[q["id"]] = res
                st.session_state.viva_history.append({
                    "qid": q["id"], "qnum": qi + 1, "qtype": q["qtype"], "topic": q["topic"],
                    "question": q["question"], "score": res["score"], "missing": res["missing"],
                    "matched": res["matched"], "reference": q["reference"], "answer": answer.strip(),
                    "verdict": res["verdict"], "similarity_pct": res["similarity_pct"],
                    "coverage_pct": res["coverage_pct"], "confidence_pct": res["confidence_pct"],
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
                if res["score"] >= 8:
                    st.toast(f"Exam ready! {res['score']:.1f}/10", icon="🎉")
                    st.balloons()
                elif res["score"] >= 6:
                    st.toast(f"Good - {res['score']:.1f}/10. Add the missing terms to level up.", icon="👍")
                else:
                    st.toast(f"{res['score']:.1f}/10 - check the missing keywords and try again.", icon="💪")

        res = st.session_state.last_result.get(q["id"])
        if res:
            with card(f"fb-{q['id']}"):
                c1, c2 = st.columns([1.15, 2])
                with c1:
                    md(f'<div class="cl-score" style="color:{res["color"]}">{res["score"]:.1f}'
                       f'<span style="font-size:1.1rem;opacity:.6"> / 10</span></div>'
                       f'<div style="margin-top:.7rem">{badge(res["verdict"], res["color"])}</div>'
                       f'<div>{conf_badge(res["confidence_label"], res["confidence_pct"], res["confidence_color"], "grading confidence")}</div>')
                with c2:
                    stat_cards([
                        ("🧬", "Semantic similarity", f'{res["similarity_pct"]}%', "TF-IDF cosine similarity"),
                        ("🔑", "Key-term coverage", f'{res["coverage_pct"]}%',
                         f"{len(res['matched'])} of {len(res['matched']) + len(res['missing'])} key terms"),
                    ])
                md(bar(res["score"] * 10, res["color"]))

                md("**🔍 Why this score**")
                md("<ul>" + "".join(f"<li>{esc(w)}</li>" for w in res["why"]) + "</ul>")

                e1, e2 = st.columns(2)
                with e1:
                    md("**Your answer** - highlighted words match the key terms")
                    md(f'<div class="cl-quote cl-ans">{res["answer_html"] or "-"}</div>')
                with e2:
                    missing_clean = clean_terms(res["missing"])
                    if missing_clean:
                        md("**Missing keywords** - important terms you did not mention:")
                        md(chips(missing_clean, "miss"))
                    else:
                        st.success("You covered every key term from the reference answer. 🎉")
                    if res["matched"]:
                        md("**Covered keywords**")
                        md(chips(res["matched"], "hit"))
                speak(feedback_speech(q, res))

            with st.expander("📖 Model Reference Answer (from your notes)", expanded=True):
                md('<span class="cl-chip cl-chip-hit">green = you covered it</span>'
                   '<span class="cl-chip cl-chip-miss">red = missing from your answer</span>')
                md(f'<div class="cl-quote cl-passage">{res["reference_html"]}</div>')
                speak("Model answer. " + q["reference"])

# =========================================================================== #
# TAB 3 - Document Q&A
# =========================================================================== #
with tab3:
    st.subheader("💬 Ask your notes")
    st.caption("Answers are retrieved directly from your document with TF-IDF + cosine similarity - "
               "nothing is generated, so nothing is made up.")

    def run_search(query: str) -> None:
        st.session_state.qa_query = query

    suggestions = engine.suggested_questions(6)
    if suggestions:
        md('<div class="cl-eyebrow">Quick topic chips - click to ask</div>')
        per_row = 3
        for start in range(0, len(suggestions), per_row):
            row = suggestions[start:start + per_row]
            for col, sq in zip(st.columns(per_row), row):
                col.button(sq, key=f"sugg_{start}_{sq}", on_click=run_search, args=(sq,), **stretch(st.button))

    with st.form("qa_form", clear_on_submit=False):
        fc1, fc2 = st.columns([5, 1])
        typed = fc1.text_input("Your question", label_visibility="collapsed",
                               placeholder="Ask your notes, e.g. What is the difference between precision and recall?")
        asked = fc2.form_submit_button("🔍 Search", type="primary", **stretch(st.form_submit_button))
    if asked:
        if typed.strip():
            run_search(typed.strip())
        else:
            st.warning("Type a question first.")
    dictation("Your question", "input", "replace")

    sections = engine.sections()
    if sections:
        st.selectbox("Filter by section", ["All sections"] + sections, key="qa_section")
    section = None if st.session_state.qa_section == "All sections" else st.session_state.qa_section

    query = st.session_state.qa_query
    if query:
        result = engine.answer(query, top_k=3, section=section)
        md(f"##### Results for: *{esc(query)}*" + (f" · in **{esc(section)}**" if section else ""))
        if not result["results"]:
            st.info("No sufficiently relevant passage was found in your notes"
                    + (" for this section" if section else "")
                    + ". Try different keywords - ConceptLens only answers from what your document actually says.")
        else:
            top = result["results"][0]
            with card("qa-answer"):
                md(f'<span class="cl-eyebrow">💡 Direct answer from your notes</span> '
                   f'{conf_badge(result["confidence_label"], result["confidence_pct"], result["confidence_color"])}')
                md(f'<div class="cl-answer cl-passage">{top["answer_html"]}</div>')
                src = f"Source: sentences {top['answer_range'][0]}-{top['answer_range'][1]} (short context window)"
                if top["heading"]:
                    src += f" · section “{top['heading']}”"
                md(f'<div class="cl-meta">{esc(src)}</div>')
                speak("Answer. " + result["answer"])

            md("##### 📚 Supporting passages")
            for n, r in enumerate(result["results"], 1):
                color = EMERALD if r["relevance_pct"] >= 60 else AMBER if r["relevance_pct"] >= 35 else ROSE
                with card(f"qa-passage-{n}"):
                    top_l, top_r = st.columns([3, 2])
                    section_txt = f" · Section: {esc(r['heading'])}" if r["heading"] else ""
                    top_l.markdown(f'<span class="cl-eyebrow">Passage {n}{section_txt}</span>', unsafe_allow_html=True)
                    match_badge = badge("Match " + str(r["relevance_pct"]) + "%", color)
                    cf_badge = conf_badge(r["confidence_label"], r["confidence_pct"], r["confidence_color"])
                    top_r.markdown(f'<div style="text-align:right">{match_badge}{cf_badge}</div>',
                                   unsafe_allow_html=True)
                    md(bar(r["relevance_pct"], color))
                    md(f'<div class="cl-passage">{r["html"]}</div>')
                    md('<div class="cl-meta">The underlined sentence is the closest match to your question; '
                       'highlighted words are the terms you asked about.</div>')
                    q_total = len(r["matched_terms"]) + len(r["missing_terms"])
                    md(f'<div class="cl-meta">Why this matched: {r["query_coverage_pct"]}% of your question terms '
                       f'appear here ({r["overlap"]} of {q_total or r["overlap"]}) · '
                       f'sentences {r["sentence_range"][0]}-{r["sentence_range"][1]}</div>')
                    if r["matched_terms"]:
                        md("<b>Matching keywords</b> " + chips(r["matched_terms"], "hit"))
                    if r["missing_terms"]:
                        md("<b>Not in this passage</b> " + chips(r["missing_terms"], "miss"))
                    speak(r["text"])

# =========================================================================== #
# TAB 4 - Analytics
# =========================================================================== #
def demo_history(eng: StudyEngine) -> list:
    """Deterministic sample attempts so judges can preview the dashboard instantly."""
    demo_scores = [8.7, 5.4, 7.3, 9.2, 4.6, 6.8, 8.3, 3.9]
    recs = []
    for n, (qq, sc) in enumerate(zip(eng.questions, demo_scores), 1):
        terms = [t["surface"] for t in eng.key_terms(qq["reference"])][:3] if sc < 8 else []
        recs.append({"qid": qq["id"], "qnum": n, "qtype": qq["qtype"], "topic": qq["topic"],
                     "question": qq["question"], "score": sc, "missing": terms, "reference": qq["reference"],
                     "timestamp": "demo"})
    return recs


def style_fig(fig, height: int):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=T["text"]), margin=dict(l=10, r=10, t=20, b=10))
    fig.update_xaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    fig.update_yaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    return fig


def show_plot(fig) -> None:
    try:
        st.plotly_chart(fig, theme=None, **stretch(st.plotly_chart))
    except TypeError:
        st.plotly_chart(fig, **stretch(st.plotly_chart))


def ready_status(attempted: int, ready: float):
    """(label, colour). A calm neutral badge until the first question has been attempted."""
    if not attempted:
        return "Not Started", "#64748B"
    if ready >= 80:
        return "Exam Ready", EMERALD
    if ready >= 60:
        return "Getting There", AMBER
    return "Needs Practice", ROSE


def practice_weakest(qnum: int, qtype: str, topic: str) -> None:
    """Select the weakest topic's question in the Viva Sim and switch to that tab."""
    st.session_state.q_select = f"Q{qnum} · {qtype} · {topic}"
    st.session_state.jump_tab = "Viva Sim"
    st.toast(f"Opening Viva Sim: {topic}", icon="🎯")


with tab4:
    use_demo = False
    if not history:
        md(f'<div class="cl-kpi" style="margin-bottom:.8rem"><div class="ic">🌱</div><div>'
           f'{badge("Not Started", "#64748B")}<div class="l" style="margin-top:6px">'
           f'0 / {len(questions)} questions attempted</div></div></div>')
        st.info("📊 No viva answers yet. Head to the **🎤 Viva Sim** tab, answer a few questions, "
                "and your readiness dashboard will appear here.")
        use_demo = st.toggle("Load demo analytics preview")
    data = demo_history(engine) if use_demo else history

    if data:
        if use_demo:
            st.caption("Showing demo data - answer real questions to replace it.")
        rows = latest_attempts(data)
        df = pd.DataFrame(rows)
        df["Status"] = df["score"].apply(status_of)
        df["Label"] = df["qnum"].apply(lambda n: f"Q{n}")
        avg = df["score"].mean()
        ready = float(max(0.0, min(100.0, avg * 10)))
        best = df.loc[df["score"].idxmax()]
        status_label, status_color = ready_status(len(df), ready)

        md('<div class="cl-eyebrow">Readiness status</div>' + badge(status_label, status_color))
        kpi_cards([
            ("⭐", "Average viva score", f"{avg:.1f} / 10", False),
            ("🚀", "Readiness", f"{ready:.0f}%", False),
            ("🏆", "Strongest topic", str(best["topic"]), True),
            ("✅", "Questions completed", f"{len(df)} / {len(questions)}", False),
        ])

        g1, g2 = st.columns([2, 3])
        with g1, card("chart-gauge"):
            st.markdown("**Readiness gauge**")
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=round(ready, 1),
                number={"suffix": "%", "font": {"size": 42, "color": T["text"]}},
                gauge={"axis": {"range": [0, 100], "tickcolor": T["muted"], "ticksuffix": "%"},
                       "bar": {"color": status_color, "thickness": 0.35}, "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                       "steps": [{"range": [0, 60], "color": "rgba(239,68,68,.22)"},
                                 {"range": [60, 80], "color": "rgba(245,158,11,.24)"},
                                 {"range": [80, 100], "color": "rgba(16,185,129,.24)"}]}))
            show_plot(style_fig(gauge, 300))
        with g2, card("chart-mastery"):
            st.markdown("**Mastery by concept**")
            m = df.sort_values("score", ascending=False)
            names = [(t if len(t) <= 30 else t[:29] + "…") for t in m["topic"]]
            mastery = go.Figure(go.Bar(
                x=(m["score"] * 10).tolist(), y=[f"Q{n} · {nm}" for n, nm in zip(m["qnum"], names)], orientation="h",
                marker_color=[STATUS_COLORS[x] for x in m["Status"]],
                text=[f"{v * 10:.0f}%" for v in m["score"]], textposition="outside", cliponaxis=False))
            mastery.update_layout(showlegend=False)
            style_fig(mastery, max(300, 38 * len(m) + 80))
            mastery.update_xaxes(range=[0, 100], ticksuffix="%", dtick=20)       # 0% starts at the left edge
            mastery.update_yaxes(autorange="reversed")
            show_plot(mastery)

        ch1, ch2 = st.columns([3, 2])
        with ch1, card("chart-bar"):
            st.markdown("**Score by question**")
            bar_fig = px.bar(df, x="Label", y="score", color="Status", color_discrete_map=STATUS_COLORS,
                             category_orders={"Status": list(STATUS_COLORS)},
                             hover_data={"topic": True, "qtype": True, "Label": False, "Status": True},
                             text="score", labels={"score": "Score (/10)", "Label": "", "topic": "Topic", "qtype": "Type"})
            bar_fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", marker_line_width=0)
            bar_fig.add_hline(y=6, line_dash="dot", line_color=T["muted"], annotation_text="Pass line 6.0",
                              annotation_position="top left", annotation_font_color=T["muted"])
            bar_fig.update_layout(yaxis_range=[0, 11], legend=dict(orientation="h", y=-0.15, title=""))
            show_plot(style_fig(bar_fig, 340))
        with ch2, card("chart-donut"):
            st.markdown("**Exam readiness status**")
            counts = df["Status"].value_counts().reindex(list(STATUS_COLORS), fill_value=0)
            donut = go.Figure(go.Pie(labels=list(counts.index), values=list(counts.values), hole=0.62, sort=False,
                                     marker=dict(colors=[STATUS_COLORS[x] for x in counts.index]),
                                     textinfo="label+value"))
            donut.update_layout(showlegend=False,
                                annotations=[dict(text=f"<b>{ready:.0f}%</b><br>ready", x=0.5, y=0.5,
                                                  font_size=24, font_color=T["text"], showarrow=False)])
            show_plot(style_fig(donut, 340))

        if len(data) >= 2:
            with st.expander("📈 Score progression across all attempts"):
                prog = pd.DataFrame({"Attempt": range(1, len(data) + 1), "Score": [r["score"] for r in data]})
                line = px.line(prog, x="Attempt", y="Score", markers=True, range_y=[0, 10])
                line.update_traces(line_color=T["accent"], marker=dict(size=9, color=T["accent2"]))
                show_plot(style_fig(line, 280))

        st.subheader("🛠️ Weak Topics Action Plan")
        weak = df[df["score"] < 6.0]
        if weak.empty:
            st.success("No weak topics - every answered question scored 6.0 or higher. Keep practising! 🎉")
        else:
            st.caption(f"{len(weak)} question(s) scored below 6.0. Revise these passages before the exam:")
            plan = ["# Weak Topics Action Plan", ""]
            for _, row in weak.iterrows():
                missed = clean_terms(row["missing"]) if isinstance(row["missing"], (list, tuple)) else []
                with st.expander(f"Q{row['qnum']} · {row['topic']} - {row['score']:.1f}/10", expanded=False):
                    if missed:
                        st.markdown("**Concepts you missed**")
                        md(chips(missed, "miss"))
                    st.markdown("**Passage to revise**")
                    md(f'<div class="cl-quote">{esc(row["reference"])}</div>')
                    speak(f"Revise {row['topic']}. {row['reference']}")
                plan += [f"## Q{row['qnum']} - {row['topic']} ({row['score']:.1f}/10)",
                         f"Missed: {', '.join(missed) or '-'}", "", row["reference"], ""]
            st.download_button("⬇️ Download revision plan (.md)", data="\n".join(plan),
                               file_name="conceptlens_revision_plan.md", mime="text/markdown")

        weakest = df.loc[df["score"].idxmin()]
        st.write("")
        st.button("Practice Weakest Concept ➡️", type="primary", key="practice_weakest",
                  on_click=practice_weakest, args=(int(weakest["qnum"]), str(weakest["qtype"]), str(weakest["topic"])),
                  help=f"Jump to the Viva Sim question on: {weakest['topic']}")

# =========================================================================== #
# TAB 5 - Study session export
# =========================================================================== #
with tab5:
    st.subheader("📥 Study Session Export")
    st.caption("A clean report of your extracted concepts and viva practice results, generated on your machine.")
    if not history:
        st.info("You have not answered any viva questions yet - the report will contain your summary and concepts. "
                "Practise a few questions in the 🎤 Viva Sim tab to include scores, answers and feedback.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    report_md = engine.build_session_report(history, "md")
    report_html = engine.build_session_report(history, "html")

    attempt_rows = [{
        "Attempt": n, "Question #": r["qnum"], "Type": r.get("qtype", ""), "Topic": r["topic"],
        "Question": r["question"], "Your answer": r.get("answer", ""), "Score (/10)": r["score"],
        "Verdict": r.get("verdict", ""), "Semantic similarity %": r.get("similarity_pct", ""),
        "Key-term coverage %": r.get("coverage_pct", ""), "Grading confidence %": r.get("confidence_pct", ""),
        "Covered terms": ", ".join(r.get("matched", []) or []),
        "Missing terms": ", ".join(clean_terms(r.get("missing", []) or [])),
        "Timestamp": r.get("timestamp", ""),
    } for n, r in enumerate(history, 1)]
    attempts_df = pd.DataFrame(attempt_rows)

    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Report (.md)", data=report_md, file_name=f"conceptlens_session_{stamp}.md",
                       mime="text/markdown", **stretch(st.download_button))
    d2.download_button("⬇️ Printable report (.html)", data=report_html, file_name=f"conceptlens_session_{stamp}.html",
                       mime="text/html", **stretch(st.download_button))
    d3.download_button("⬇️ Viva results (.csv)", data=attempts_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"conceptlens_viva_results_{stamp}.csv", mime="text/csv",
                       disabled=attempts_df.empty, **stretch(st.download_button))
    st.caption("Tip: open the .html report in your browser and use Print → Save as PDF for a shareable copy.")

    if not attempts_df.empty:
        st.markdown("**Attempt log**")
        st.dataframe(attempts_df[["Attempt", "Question #", "Topic", "Score (/10)", "Verdict", "Semantic similarity %",
                                  "Key-term coverage %", "Grading confidence %", "Missing terms"]],
                     hide_index=True, **stretch(st.dataframe))
    with st.expander("👀 Preview the Markdown report"):
        st.markdown(report_md)
