"""Three documented checks: the app's output against direct Python predictions."""
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

m = joblib.load("model/models.joblib")
cases = [("below", "3", 2, 0, 1, 1, "8", "70"),
         ("above", "17", 3, 0, 9, 1, "28", "50"),
         ("invalid", "25", 3, 0, 9, 1, "28", "50")]
for name, hr, day, hol, month, weather, temp, hum in cases:
    at = AppTest.from_file("app.py", default_timeout=60).run()
    for box, v in zip(at.selectbox, [day, hol, month, weather]):
        box.set_value(v)
    for box, v in zip(at.text_input, [hr, temp, hum]):
        box.input(v)
    at.button[0].click().run()
    assert not at.exception
    if name == "invalid":
        print(name, [e.value for e in at.error], "metrics:", len(at.metric))
        continue
    row = pd.DataFrame([dict(hr=int(hr), weekday=day, holiday=hol, mnth=month,
                             weathersit=weather, temp_c=float(temp), hum_pct=float(hum))])[m["features"]]
    q, c = m["regressor"].predict(row)[0], int(m["classifier"].predict(row)[0])
    shown = [e.value for e in list(at.warning) + list(at.success)][0]
    assert at.metric[0].value.startswith(f"{max(q, 0):.0f} ") and shown.startswith(m["labels"][c])
    print(name, "direct:", round(float(q), 2), c, "| app:", at.metric[0].value, "|", shown)
