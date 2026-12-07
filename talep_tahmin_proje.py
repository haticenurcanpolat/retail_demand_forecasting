import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
import warnings

from pyexpat import features

from dateutil.rrule import weekday

warnings.filterwarnings('ignore')
df=pd.read_csv('retail_sales.csv')
df.head()
df.info()
df.describe()
print(df.head())
#VERİYİ TANIMA
df.info()
df.describe()
df.shape
df.columns

#EKSİK VERİ ANALİZİ
eksik=df.isnull().sum()
oran=(df.isnull().mean()*100).round(1)
eksik_df=pd.DataFrame({
    "eksik_sayi":eksik,
    "eksik_oran":oran
}).query("eksik_sayi>0").sort_values('eksik_oran',ascending=False)
print(eksik_df.head())

#YİNELENEN VERİLERİ İNCELEME
tekrar_sayisi=df.duplicated().sum()
print(f'Tam tekrar satır sayısı: {tekrar_sayisi}')
df[df.duplicated(keep=False)]

#VERİ TİPLERİ VE FORMATLARI DÜZENLEME
#Herhangi bir sütunu incelemek istersek
df.columns=df.columns.str.strip()
sutun="date"
print("----VERİ TİPİ----")
print(df[sutun].dtype)
print("\n--- İLK 5 DEĞER ---")
print(df[sutun].head())
print("\n--- BENZERSİZ DEĞERLER VE DAĞILIMI ---")
print(df[sutun].value_counts(dropna=False).head(10))
#Tüm sütun isimlerini ekrana yazdırma
print(df.columns.tolist())

#FEATURE ENGİNEERING
#Tarih sütunlarını parçalarına ayır
df["date"]=pd.to_datetime(df["date"])
df["year"]=df["date"].dt.year
df["month"]=df["date"].dt.month
df["day"]=df["date"].dt.day
df["day_of_week"]=df["date"].dt.dayofweek
df["is_weekend"]=df["day_of_week"].isin([5,6]).astype(int)
#Lag Features (Gecikmeli Değişkenler)
#lag1: Ürün 1 gün önce kaç sattı?
df["sales_lag_1"]=df.groupby(["store_id", "item_id"])["sales"].shift(1)
df["sales_lag_7"]=df.groupby(["store_id", "item_id"])["sales"].shift(7)
df["sales_lag_30"]=df.groupby(["store_id", "item_id"])["sales"].shift(30)
#Hareketli Ortalamalar(Rolling Feature)
df["sales_roll_mean_7"]=df.groupby(["store_id", "item_id"])["sales"].transform(lambda x: x.shift(1).rolling(window=7).mean())
print(df.head(10))

#AYKIRI DEĞER ANALİZİ
#veri görselleştirme yöntemlerinden yararlanalım
import matplotlib.pyplot as plt
import seaborn as sns
#yanyana 2 grafik alanı açalım
fig, axes = plt.subplots(1, 2, figsize=(12,6))
#1. Grafik: Ürün fiyatlarının(price) aykırı değerleri
sns.boxplot(data=df, y="price", ax=axes[0])
axes[0].set_title("Ürün Fiyat Dağilımı")
#2. Grafik: Satış Hacminin (sales) Aykırı Değerleri
sns.boxplot(data=df, y="sales", ax=axes[1])
axes[1].set_title("Satış Hacmi Dağilımı")
plt.tight_layout()
plt.show()
# Scatter Plot ile iki veri arasındaki ilişki
plt.figure(figsize=(10,6))
#X ekseni: fiyat(price) Y ekseni: satış hacmi(Sales Volume)
sns.scatterplot(data=df, x="price", y="sales")
#Grafiğe başlık ve etiket ekleme
plt.title("Ürün Fiyatı ile Satış Hacmi İlişkisi")
plt.xlabel("Ürün Fiyatı(price)")
plt.ylabel("Satış Hacmi(sales)")
plt.tight_layout
plt.show()
#IQR YÖNTEMİ
#Q1 ve Q3 değerlerini hesaplayalım
Q1=df["price"].quantile(0.25)
Q3=df["price"].quantile(0.75)
IQR=Q3 - Q1
#Alt ve Üst sınırları belirleyelim
alt_sinir=Q1-1.5*IQR
ust_sinir=Q3+1.5*IQR
print(f"Alt sınır: {alt_sinir}")
print(f"Üst sınır: {ust_sinir}")
#Bu sınırların dışında kalan ürünleri filtreleyelim
aykirilar=df[(df["price"]<alt_sinir) | (df["price"]>ust_sinir)]
print(f"Aykırı değer sayısı: {len(aykirilar)}")
#Z-Score Yöntemi
from scipy import stats
#Fiyat sütununun Z skorları
z_skorları=stats.zscore(df["price"])
#Z skoru 3 ten büyük olanlar
aykırı_z=df[abs(z_skorları)>3]
print(f"Z skoru 3 ten büyük olan ürün sayısı: {len (aykırı_z)}")
#Log Dönüşümü (Log Transformation)
import numpy as np
import matplotlib.pyplot as plt
#Fiyat sütununun logaritmasını alarak yeni bir sütun oluştur
df["sales_log"]=np.log1p(df["sales"])
#Karşılaştırmalı histogram çizdirelim
fig, axes = plt.subplots(1, 2, figsize=(12,6))
#Histogramları axes kutusunun içine yerleştirelim
df["sales"].hist(bins=50, ax=axes[0])
axes[0].set_title("Satışlar (Normal Hali)")
df["sales_log"].hist(bins=50, ax=axes[1])
axes[1].set_title("Satışlar (Log Dönüşümlü)")
plt.tight_layout()
plt.show()

#Eksik tarih kontrolü(Zaman Serisi Kesintisizliği)
#Tüm mağaza ve ürünler için eksik günleri tamamla
df=df.set_index("date")
df=df.groupby(["store_id", "item_id"]).resample("D").asfreq()
#Eksik satış değerini 0 yap
df["sales"]=df["sales"].fillna(0)
df["price"]=df.groupby(["store_id", "item_id"])["price"].ffill()
df["promo"]=df["promo"].fillna(0)
#index i tekrar sütun haline getir
df=df.reset_index()
#Kategorik değişkenlerin tip dönüşümü(Encoding)
df["store_id"]=df["store_id"].astype("category")
df["item_id"]=df["item_id"].astype("category")
print("Kategorik dönüşüm tamamlandı. Tipler: ")
print(df[["store_id", "item_id"]].dtypes)
#Fiyat sütunundaki boşlıkları giderme
print("Fiyat Sütunundaki eksik sayısı:", df["price"].isnull().sum())
df["price"]=df["price"].fillna(df.groupby("item_id")["price"].transform("mean"))
#Aykırı değer baskılama(Winsorization)
import numpy as np
q_hi=df["sales"].quantile(0.99)
df["sales"]=np.where(df["sales"]>q_hi,df["sales"],df["sales"])
print(f"Satış sütunu uç değerler %99 luk dilime ({q_hi} göre baskılandı.")

#LightGBM MODEL KURULUMU VE EĞİTİMİ
import lightgbm as lg
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
#1. Modelde kullanacağımız Özellikleri(Features) ve Hedef Değişkenleri(Target) Belirleme
#Tarih ve ID gibi direkt modelin sayısal öğrenmesini boğacak sütunları bağımsız değişkenlerden hariç tut
features=["price","promo","weekday","month","is_weekend",
          "sales_lag_1","sales_lag_7","sales_lag_30","sales_roll_mean_7"]
target="sales"
#2. İlk aşamada bahsettiğimiz NaN (İlk 30 gün boşluklar) model eğitimden çıkarıyoruz
model_df=df.dropna(subset=features+[target])
x=model_df[features]
y=model_df[target]
#3. Veriyi Eğitim (%80) ve Test (%20) olarak ayırma
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
print(f"Eğitimin veri seti boyutu: {x_train.shape}")
print(f"Test veri seti boyutu: {x_test.shape}")
#4. LightGBM Modeli Tanımlama ve Eğitim
lgb_model=lg.LGBMRegressor(
    n_estimators=100,
    learning_rate=0.05,
    random_state=42
)
print("\Model eğitiliyor, lütfen bekleyin...")
lgb_model.fit(x_train, y_train)
print("Model eğitimi başarı ile tamamlandı")
#5. Test verisi üzerinden Tahmin yapma ve başarıyı ölçme(MAE)
predictions=lgb_model.predict(x_test)
mae=mean_absolute_error(y_test,predictions)
print(f"\nModel Test Sonucu-MAE: {mae:.4f}")
#Hangi Sütun Model için daha önemli?
importance=pd.DataFrame({
    "feature": features,
    "importance": lgb_model.feature_importances_
}).sort_values("importance", ascending=False)
print("\n----MODEL İÇİN EN ÖNEMLİ ÖZNİTELİKLER----")
print(importance)

#RECURSİVE(ZİNCİRLEME) TAHMİN KODU (GELECEK 1 AY)
print("RECURSİVE(ZİNCİRLEME) TAHMİN KODU (GELECEK 1 AY)")
import pandas as pd
import numpy as np
#1. Verideki en son tarihi bul
last_date=df["date"].max()
#Tahminleri saklamak için boş bir liste oluştur
future_predictions=[]
#Gelecek 30 gün için simulasyon döngüsü
print("\Gelecek 30 gün için tahminler simüle ediliyor...")
#Not: Gerçek senaryoda her mağaza ve her ürün için bu döngü çalıştırılır.
#Burada test etmek için son veri setindeki son durumu baz alıyoruz.
current_df=df.copy()
for day in range(1,31):
    target_date=last_date+pd.Timedelta(days=day)
    #O günün tarih özelliklerini türet
    weekday=target_date.dayofweek
    month=target_date.month
    is_weekend=1 if weekday in [5,6] else 0
    #Örnek simulasyon için son bilinen fiyat ve promo değerlerini alalım
    #Gerçek projede gelecekteki kampanya planları buraya yüklenir
    last_row=current_df.iloc[-1]
    price=last_row["price"]
    promo=0 #Gelecekte kapanya olmadığı varsayıldı
    #Geçmiş lag değerlerini son verilerden alıyoruz
    sales_lag_1=last_row["sales"]
    sales_lag_7=current_df["sales"].iloc[-7] if len(current_df)>=7 else sales_lag_1
    sales_lag_30 = current_df["sales"].iloc[-30] if len(current_df) >= 30 else sales_lag_1
    sales_roll_mean_7=current_df["sales"].tail(7).mean()
    #Model için input verisi oluştur
    x_new=pd.DataFrame([{
        "price": price,
        "promo": promo,
        "weekday": weekday,
        "month": month,
        "is_weekend": is_weekend,
        "sales_lag_1": sales_lag_1,
        "sales_lag_7": sales_lag_7,
        "sales_lag_30": sales_lag_30,
        "sales_roll_mean_7": sales_roll_mean_7
    }])
    #Model ile bu günün satışını tahmin et
    pred_sales=lgb_model.predict(x_new)[0]
    #Tahmin edilen değeri listeye kaydet
    future_predictions.append({
        "date": target_date,
        "predicted_sales": pred_sales,
    })
    #Recursive Mantık
    new_row=pd.DataFrame({"data":[target_date], "sales":[pred_sales]})
    current_df=pd.concat([current_df,new_row],ignore_index=True)
#Sonuçları DataFrame Yap
future_df=pd.DataFrame(future_predictions)
print("\n----GELECEK 1 AYIN TALEP TAHMİNİ----")
print(future_df)

######## GRAFİKLER ######
#1.Feature Importance Grafiği
import matplotlib.pyplot as plt
import seaborn as sns
#modelin importance verisini görselleştirme
plt.figure(figsize=(10,6))
f_list=importance.iloc[:,0].values
i_scores=importance.iloc[:,1].values
plt.barh(f_list, i_scores, color="teal")
plt.title("LightGBM Model Feature importance Düzeyi")
plt.xlabel("Önem Skoru")
plt.ylabel("Öznitelikler")
plt.tight_layout()
#Grafik olarak kaydet
plt.savefig("feature_importance.png",dpi=300)
plt.show()
print("Feature Importance Grafiği 'feature_importance.png'olarak kaydedildi")

#2.Satış Trendi ve Gelecek Tahmini Grafiği
plt.figure(figsize=(12,6))
#Son 60 günlük gerçek satışlar
recent_actuals=df.tail(60)
plt.plot(recent_actuals["date"], recent_actuals["sales"], label="Geçmiş Gerçek Satışlar", color="blue")
#Gelecek 1 Aylık Tahminler
plt.plot (future_df["date"], future_df["predicted_sales"], label="Gelecek 1 AY Tahmini", color="orange", linestyle="--")
plt.title("Perakende Satış Trendi ve Gelecek 1 Ay Tahmini")
plt.xlabel("Tarih")
plt.ylabel("Satış Adedi")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
#Grafik olarak kaydet
plt.savefig("sales_trend.png",dpi=300)
plt.show()
print("Satış trendi grafiği 'sales_trend.png'olarak kaydedildi")

#3.Aykırı Değer Dağılım Grafiği(Winsorization Öncesi ve Sonrası)
plt.figure(figsize=(8,6))
plt.boxplot(df["sales"].dropna(), vert=True, patch_artist=True, boxprops=dict(facecolor="skyblue"))
plt.title("Satış Sütunu Aykırı Değer Dağılımı")
plt.ylabel("Satış Miktarı")
plt.tight_layout()
#Grafik olarak kaydet
plt.savefig('outlier_analysis.png',dpi=300)
plt.show()
print("Aykırı Değer Grafiği 'outlier_analysis.png'olarak kaydedildi")













































