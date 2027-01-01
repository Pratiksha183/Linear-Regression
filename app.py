import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "linearregression.pkl"), "rb") as f:
    model = pickle.load(f)

if not hasattr(model, "regressor_"):
    raise SystemExit("linearregression.pkl is the old model. Run the new training code first.")

app = Flask(__name__)

# Dropdown names come from the encoder saved inside the model
prep = model.regressor_.named_steps["columntransformer"]
TEXT_COLS = ["Brand", "Model", "Fuel_Type", "Transmission", "Owner_Type"]
CHOICES = dict(zip(TEXT_COLS, prep.named_transformers_["text"].categories_))

# (column, label, default for number boxes)
FIELDS = [
    ("Brand", "Brand", None),
    ("Model", "Model", None),
    ("Year", "Year", 2015),
    ("Kilometers_Driven", "Kilometers driven", 50000),
    ("Fuel_Type", "Fuel type", None),
    ("Transmission", "Transmission", None),
    ("Owner_Type", "Owner type", None),
    ("Mileage", "Mileage (km/l)", 18),
    ("Engine", "Engine (CC)", 1500),
    ("Power", "Power (bhp)", 100),
    ("Seats", "Seats", 5),
]

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Used Car Price Estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#1f2937;--navy:#14284b;--blue:#1d4ed8;--line:#d8dee8}
*{box-sizing:border-box}
body{margin:0;font-family:Sora,sans-serif;color:var(--ink);background:#f4f6f9}
header{background:var(--navy);color:#fff;padding:24px max(16px,calc((100% - 948px)/2))}
h1{margin:0 0 4px;font-size:1.5rem}
header div{font-size:.85rem;color:#c9d3e6}
main{max-width:980px;margin:24px auto;padding:0 16px;display:grid;gap:20px;grid-template-columns:3fr 2fr;align-items:start}
.panel{background:#fff;border:1px solid var(--line);border-radius:8px;padding:24px}
form{display:grid;gap:18px}
fieldset{border:0;margin:0;padding:0;min-width:0}
legend,label.t{font-weight:600;font-size:.85rem;margin-bottom:8px;display:block}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chips input{position:absolute;opacity:0}
.chips span{display:block;padding:8px 14px;border:1px solid var(--line);border-radius:6px;cursor:pointer;font-size:.82rem}
.chips input:checked+span{background:var(--navy);border-color:var(--navy);color:#fff}
.chips input:focus-visible+span{outline:2px solid var(--blue);outline-offset:2px}
input[type=range]{width:100%;accent-color:var(--blue)}
output{float:right;color:var(--blue)}
button{padding:13px;border:0;border-radius:6px;background:var(--blue);color:#fff;font:600 .95rem Sora;cursor:pointer}
button:hover{background:#1e40af}
.result{position:sticky;top:16px;text-align:center;border-top:4px solid var(--navy)}
.result.leave{border-top-color:#b42318}
.result.stay{border-top-color:#067647}
.result h2{font-size:1.3rem;margin-top:0}
.leave h2{color:#b42318}
.stay h2{color:#067647}
.result p{font-size:.85rem;color:#556070}
.dots{display:flex;justify-content:center;gap:8px}
.dots i{width:18px;height:18px;border-radius:50%;background:#067647}
.dots i.leave{background:#b42318}
@media(max-width:720px){main{grid-template-columns:1fr}.result{position:static}}
select,input[type=number]{width:100%;padding:10px;border:1px solid var(--line);border-radius:6px;font:inherit;background:#fff}
form{grid-template-columns:1fr 1fr}
button{grid-column:1/-1}
.price{font-size:2rem;font-weight:700;color:var(--navy)}
@media(max-width:520px){form{grid-template-columns:1fr}}
</style>
</head><body>
<header><h1>Used Car Price Estimator</h1><div>Enter the car's details to estimate its price.</div></header>
<main>
<form class="panel" method="post" action="/#result"
 onsubmit="this.querySelector('button').textContent='Estimating...'">
{% for name, label, default in fields %}
<fieldset><label class="t" for="{{name}}">{{label}}</label>
{% if name in choices %}<select id="{{name}}" name="{{name}}">
{% for v in choices[name] %}<option {{'selected' if values[name]==v}}>{{v}}</option>{% endfor %}
</select>{% else %}
<input type="number" id="{{name}}" name="{{name}}" value="{{values[name]}}" min="0" step="any" required>
{% endif %}</fieldset>
{% endfor %}
<button>Estimate price</button>
</form>
<section class="panel result" id="result" aria-live="polite">
{% if price is none %}<h2>No estimate yet</h2><p>Fill in the details and press Estimate price.</p>
{% else %}<h2>Estimated price</h2><div class="price">{{ "{:,.0f}".format(price) }}</div>
<p>In the same unit as the training data.</p>{% endif %}
</section>
</main></body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    values = {n: CHOICES[n][0] if n in CHOICES else d for n, _, d in FIELDS}
    price = None
    if request.method == "POST":
        for name in values:
            if name in CHOICES:
                v = request.form.get(name)
                ok = v in [str(x) for x in CHOICES[name]]
            else:
                v = request.form.get(name, type=float)
                ok = v is not None and 0 <= v <= 1e7
                if ok and v.is_integer():
                    v = int(v)
            if not ok:
                return f"Invalid value for {name}", 400
            values[name] = v
        price = float(model.predict(pd.DataFrame([values]))[0])
    return render_template_string(PAGE, fields=FIELDS, choices=CHOICES, values=values, price=price)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))