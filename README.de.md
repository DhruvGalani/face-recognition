# Gesichtserkennungssystem

Eine Web-App und ein Webcam-Tool, die Gesichter finden und registrierte Personen
erkennen. Nicht registrierte Personen werden als `Unbekannt` angezeigt.

[English version](README.md)

**Live-Demo:** https://face-recognition-dhruv.streamlit.app/?lang=de

## Funktionen

- Automatische Registrierung per Kamera ohne Knopfdruck: vorne, links, rechts, oben und unten
- Automatische Prüfung der Kopfhaltung anhand der Gesichtspunkte
- Erkennung mehrerer Gesichter mit Ähnlichkeitswert
- Einstellbarer Schwellenwert
- Oberfläche auf Deutsch und Englisch
- Echtzeit-Erkennung über die Webcam (lokal, `live.py`)

## Funktionsweise

1. Das vortrainierte Modell InsightFace `buffalo_l` findet jedes Gesicht.
2. Jedes Gesicht wird in ein Embedding mit 512 Zahlen umgewandelt.
3. Das Embedding wird per Kosinus-Ähnlichkeit mit den registrierten verglichen.
4. Liegt der beste Wert unter dem Schwellenwert, ist das Gesicht `Unbekannt`.

## Lokal starten

    pip install -r requirements.txt
    streamlit run app.py
    python live.py --register NAME --lang de
    python live.py --lang de

## Datenschutz und Grenzen

- Die Web-App speichert Embeddings nur für die Dauer einer Sitzung im Arbeitsspeicher.
- `live.py` speichert Embeddings lokal in `data/faces.npz`.
- Embeddings sind biometrische Daten: Personen nur mit Einwilligung registrieren.
- Keine Lebenderkennung: Ein Foto kann das System täuschen.
  Nicht zur Zugangskontrolle verwenden.
- Die vortrainierten InsightFace-Modelle sind nur für nicht-kommerzielle Forschung.
