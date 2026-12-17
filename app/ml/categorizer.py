"""ML expense categoriser: char n-gram TF-IDF + logistic regression on noisy bank descriptions."""
import random
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

MERCHANTS: dict[str, list[str]] = {
    "Groceries": ["BIGBASKET", "BLINKIT", "ZEPTO", "DMART", "RELIANCE FRESH", "MORE SUPERMARKET",
                  "SPENCERS", "NATURES BASKET", "INSTAMART", "KIRANA STORE", "LICIOUS", "MILKBASKET"],
    "Dining": ["SWIGGY", "ZOMATO", "DOMINOS PIZZA", "MCDONALDS", "STARBUCKS", "KFC", "BARBEQUE NATION",
               "CAFE COFFEE DAY", "BEHROUZ BIRYANI", "PIZZA HUT", "SUBWAY", "PARADISE BIRYANI"],
    "Transport": ["UBER", "OLA CABS", "RAPIDO", "HP PETROL PUMP", "INDIAN OIL FUEL", "BHARAT PETROLEUM",
                  "HYDERABAD METRO", "FASTAG RECHARGE", "BLUSMART", "TSRTC BUS", "SHELL FUEL", "NAMMA YATRI"],
    "Shopping": ["AMAZON", "FLIPKART", "MYNTRA", "AJIO", "CROMA", "RELIANCE DIGITAL", "IKEA",
                 "DECATHLON", "NYKAA", "LIFESTYLE STORES", "APPLE STORE", "TATA CLIQ"],
    "Entertainment": ["NETFLIX", "SPOTIFY", "PVR CINEMAS", "BOOKMYSHOW", "HOTSTAR", "YOUTUBE PREMIUM",
                      "INOX MOVIES", "PRIME VIDEO", "STEAM GAMES", "SONYLIV", "PLAYSTATION STORE", "GAANA"],
    "Bills & Utilities": ["AIRTEL", "JIO RECHARGE", "TSSPDCL ELECTRICITY", "BESCOM", "ACT FIBERNET",
                          "HOUSE RENT LANDLORD", "BSNL", "VI POSTPAID", "TATA POWER", "HYDERABAD WATER BOARD",
                          "INDANE GAS", "MAINTENANCE SOCIETY"],
    "Travel": ["IRCTC", "MAKEMYTRIP", "INDIGO AIRLINES", "GOIBIBO", "OYO ROOMS", "REDBUS", "AIR INDIA",
               "AIRBNB", "CLEARTRIP", "VISTARA", "TAJ HOTELS", "YATRA"],
    "Health": ["APOLLO PHARMACY", "PRACTO", "MEDPLUS", "1MG", "NETMEDS", "APOLLO HOSPITALS", "LENSKART",
               "CULT FIT", "PHARMEASY", "MANIPAL HOSPITAL", "DR LAL PATHLABS", "TATA 1MG"],
    "Income": ["SALARY NOVA TECH", "SALARY CREDIT INFOSYS", "FREELANCE PAYMENT", "INTEREST CREDIT",
               "DIVIDEND CREDIT", "REFUND CREDIT", "SALARY TCS", "STIPEND CREDIT", "CASHBACK CREDIT",
               "BONUS PAYOUT", "UPI CREDIT FROM FRIEND", "SALARY WIPRO"],
}
_PREFIXES = ["", "", "UPI-", "POS ", "ONLINE ", "ECOM ", "NEFT-", "IMPS-"]
_SUFFIXES = ["", " {n}", " ORDER {n}", "*{n}", " MUMBAI", " HYDERABAD", " BANGALORE", " PVT LTD", " REF {n}"]


def normalize_merchant(description: str) -> str:
    text = description.upper()
    text = re.sub(r"^(UPI|POS|ONLINE|ECOM|NEFT|IMPS)[-\s]+", "", text)
    text = re.sub(r"[^A-Z& ]", " ", text)
    words = [w for w in text.split() if w not in {"ORDER", "REF", "PVT", "LTD", "MUMBAI", "HYDERABAD", "BANGALORE"}]
    return " ".join(words[:2]) or description.upper()[:30]


def noisy(merchant: str, rng: random.Random) -> str:
    n = rng.randint(1000, 99999)
    return (rng.choice(_PREFIXES) + merchant + rng.choice(_SUFFIXES)).replace("{n}", str(n))


def synth_dataset(merchants: dict[str, list[str]], per_merchant: int, seed: int):
    rng = random.Random(seed)
    texts, labels = [], []
    for cat, names in merchants.items():
        for m in names:
            for _ in range(per_merchant):
                texts.append(noisy(m, rng))
                labels.append(cat)
    return texts, labels


def _pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, C=10.0)),
    ])


class Categorizer:
    def __init__(self, pipeline: Pipeline | None = None, metrics: dict | None = None) -> None:
        self.pipeline, self.metrics = pipeline, metrics or {}

    @classmethod
    def train(cls, seed: int = 42) -> "Categorizer":
        # Honest evaluation: hold out whole merchants the model has never seen.
        rng = random.Random(seed)
        train_m, test_m = {}, {}
        for cat, names in MERCHANTS.items():
            shuffled = names[:]
            rng.shuffle(shuffled)
            test_m[cat], train_m[cat] = shuffled[:3], shuffled[3:]
        Xtr, ytr = synth_dataset(train_m, 30, seed)
        Xte, yte = synth_dataset(test_m, 10, seed + 1)
        probe = _pipeline().fit(Xtr, ytr)
        pred = probe.predict(Xte)
        metrics = {
            "unseen_merchant_accuracy": round(accuracy_score(yte, pred), 3),
            "unseen_merchant_macro_f1": round(f1_score(yte, pred, average="macro"), 3),
            "n_train": len(Xtr), "n_test": len(Xte),
        }
        X, y = synth_dataset(MERCHANTS, 30, seed)  # final model sees every merchant
        return cls(_pipeline().fit(X, y), metrics)

    def predict(self, description: str) -> tuple[str, float]:
        if not isinstance(description, str):
            raise TypeError("merchant description must be a string")
        if not description.strip():
            raise ValueError("merchant description must not be empty")
        proba = self.pipeline.predict_proba([description])[0]
        i = int(proba.argmax())
        return str(self.pipeline.classes_[i]), float(proba[i])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "metrics": self.metrics}, path)

    @classmethod
    def load_or_train(cls, model_dir: str) -> "Categorizer":
        path = Path(model_dir) / "categorizer.joblib"
        if path.exists():
            blob = joblib.load(path)
            return cls(blob["pipeline"], blob["metrics"])
        model = cls.train()
        model.save(path)
        return model
