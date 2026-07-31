# AI-Based Child Safety Monitoring System (FYP)

🎓 Final Year Project — BS Information Technology  
🏫 International Islamic University Islamabad (IIUI)

## 📌 Project Overview

This project is an **AI-Based Child Safety Monitoring System** designed to help parents monitor potentially dangerous situations using **on-device AI, audio analysis, camera recording, and screen recording** on Android.

The system continuously listens to audio using the device microphone and uses a Machine Learning model to detect distress sounds such as **crying or screaming**. When a risky situation is detected, the system automatically:

- Records short camera video
- Records screen activity
- Saves audio evidence
- Sends an alert to the parent

The system follows a **trigger-based and privacy-aware approach**, where camera and screen recording only start when a risk is detected.

---

## 🎯 MVP Scope (Current Implementation)

### Included (MVP)
- 🎤 Continuous background audio monitoring
- 🤖 AI-based cry/scream detection
- ⚠️ Risk decision logic (Safe / Danger)
- 📷 Trigger-based camera recording
- 🖥️ Trigger-based screen recording
- 💾 Local storage of evidence
- 🔔 Parent alerts (Firebase / SMS)
- 📊 Activity logs

### Future Work (Not in MVP)
- Facial recognition
- Child voice identification
- Aggressive speech NLP
- Encrypted evidence storage
- Smartwatch / IoT integration
- Cloud dashboard

---

## 🧠 System Architecture (High Level)

