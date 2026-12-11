import numpy as np
import pandas as pd
import requests


def acf(base, quotes):
    r = requests.get(
        "https://api.frankfurter.dev/v2/rates",
        params={"from": "2025-01-01", "to": "2025-12-31", "base": base, "quotes": quotes,"providers": "ecb"},
        timeout=60,
    )
    df = pd.DataFrame(r.json())
    for q, g in df.groupby("quote"):
        s = g.set_index("date")["rate"].astype(float)
        print(base, q, len(s), round(float(np.log(s).diff().autocorr(1)), 3))


acf("EUR", "USD,GBP")
acf("ZAR", "USD,EUR")