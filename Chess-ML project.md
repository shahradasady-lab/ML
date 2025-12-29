# ♟️ Chess Talent Identification Using Machine Learning

## 1️⃣ خلاصه پروژه
هدف این پروژه، طراحی یک سیستم هوشمند برای **استعدادیابی در ورزش شطرنج** با استفاده از یادگیری ماشین است.  
سیستم با دریافت اطلاعات فردی، تمرینی و شناختی بازیکن، توانایی بالقوه او را برای پیشرفت در شطرنج ارزیابی کرده و در مراحل پیشرفته‌تر، نتیجه مسابقات را نیز پیش‌بینی می‌کند.

---

## 2️⃣ پروژه‌ها و مقالات مشابه
### پروژه‌های GitHub
- Chess Skill Prediction using ML
- Elo Rating Prediction Models
- Chess Game Analysis with AI

### مقالات علمی
- The Role of Machine Learning in Talent Identification for Sports (JSSM)
- Quantifying Human Performance in Chess (ArXiv)
- AI-based Player Performance Analysis

(جزئیات در فایل docs/related_articles.md)

---

## 3️⃣ روش‌های پیشنهادی در مقالات و تفاوت آن‌ها
| روش | کاربرد | تفاوت در پیاده‌سازی |
|----|-------|------------------|
| Logistic Regression | طبقه‌بندی استعداد | ساده، سریع |
| Random Forest | تصمیم‌گیری چندمعیاره | دقت بالاتر |
| Neural Networks | تحلیل پیچیده | نیازمند دیتای زیاد |
| Elo-based Models | پیش‌بینی مسابقه | مخصوص شطرنج |

---

## 4️⃣ روش انتخاب‌شده و دلیل آن
در این پروژه از **Logistic Regression** برای استعدادیابی و **Random Forest** برای پیش‌بینی مسابقه استفاده شده است، زیرا:
- حجم دیتاست محدود است
- تفسیر نتایج آسان‌تر است
- سرعت اجرا بالا و مناسب پروژه دانشگاهی است

---

## 5️⃣ کد مقاله‌محور برای استعدادیابی شطرنج
کد پروژه در فایل `app.py` قرار دارد و شامل:
- آموزش مدل
- دریافت ورودی کاربر
- پیش‌بینی استعداد و نتیجه مسابقه

---

## 6️⃣ نمایش خروجی‌ها
نمونه خروجی‌ها در پوشه `outputs/` قرار دارند:
- پیش‌بینی استعداد بازیکن
- احتمال برد در مسابقه

(در نسخه ارائه، خروجی به‌صورت رابط کاربری Streamlit نمایش داده می‌شود)

---

## 7️⃣ دیتاست پروژه
### دیتاست ایرانی (شبیه‌سازی‌شده بر اساس واقعیت)
- اطلاعات سنی
- ساعات تمرین
- امتیاز تمرکز
- سابقه مسابقات
در صورت دسترسی، می‌توان از دیتاست‌های بین‌المللی FIDE نیز استفاده کرد.

---

## 8️⃣ فناوری‌ها و توسعه‌های آینده
علاوه بر استعدادیابی شطرنج، این پروژه می‌تواند توسعه یابد برای:
- تحلیل سبک بازی بازیکن
- پیشنهاد برنامه تمرینی شخصی‌سازی‌شده
- تحلیل بازی‌ها (PGN Analysis)
- تشخیص تقلب
- تحلیل تمرکز با ویدئو (Pose Detection)

---

## 9️⃣ روش‌های جمع‌آوری داده از بازیکن
- ثبت حرکات بازی (PGN)
- ریتینگ و نتایج مسابقات
- تحلیل زمان فکر کردن
- تحلیل حرکات سر و چشم
- ثبت الگوهای استراتژیک

---

## 🔟 چالش‌ها و کاربردها
### چالش‌ها:
- کمبود دیتاست واقعی
- تفاوت سبک‌های بازی
- عوامل روان‌شناختی

### کاربردها:
- آکادمی‌های شطرنج
- فدراسیون‌ها
- آموزش آنلاین
- انتخاب بازیکن برای تیم‌ها

---

## 1️⃣1️⃣ موارد تکمیلی
- استفاده از UI
- تحلیل چندمرحله‌ای
- تمرکز بر کاربرد عملی
- قابلیت توسعه به تصویر و ویدئو
- مستندسازی کامل پروژه

---
---

# 🟢 app.py 

```python
import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.title("♟️ Chess Talent Identification")

df = pd.read_csv("data/iranian_chess_talent_dataset.csv")

X = df[["age", "training_hours", "focus_score"]]
y = df["talent"]

model = LogisticRegression()
model.fit(X, y)

age = st.slider("سن", 7, 40)
hours = st.slider("ساعات تمرین هفتگی", 1, 40)
focus = st.slider("امتیاز تمرکز", 1, 10)

if st.button("تحلیل استعداد"):
    res = model.predict([[age, hours, focus]])
    if res[0] == 1:
        st.success("استعداد مناسب برای شطرنج")
    else:
        st.warning("نیاز به تمرین و توسعه بیشتر")

## مقالات مرتبط
- The Role of Machine Learning in Talent Identification for Sports
- Quantifying Human Performance in Chess (ArXiv)
- AI Applications in Chess Analytics
