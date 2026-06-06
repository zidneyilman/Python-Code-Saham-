import pandas as pd
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

data = pd.DataFrame({
    "price": [276,276,276,276,276,276,276,276,278,278,278,278,278,278,278,278,278],
    "lot": [2,1,2,16,9,7,79,509,65,8,12,76,41,50,23,5,10],
    "bid_lot": [3255,607,125,719,860,3255,607,125,719,860,3255,607,125,719,860,3255,607],
    "offer_lot": [140,2826,1019,318,4528,140,2826,1019,318,4528,140,2826,1019,318,4528,140,2826],
    "signal": [1,1,1,1,1,1,0,0,1,1,1,1,1,1,1,1,1]
})

data["density"] = data["bid_lot"] / (data["bid_lot"] + data["offer_lot"])

X = data[["price", "lot", "density"]]
y = data["signal"]

split = int(len(data) * 0.8)
X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]
knn = KNeighborsClassifier(n_neighbors=3)
start_knn = time.perf_counter()
knn.fit(X_train, y_train)
prediksi = knn.predict(X_test)
akurasi = accuracy_score(y_test, prediksi)
end_knn = time.perf_counter()
waktu_knn = end_knn - start_knn
buy_thresholds = [0.4, 0.5, 0.6, 0.7, 0.8]
sell_thresholds = [0.1, 0.2, 0.3, 0.4]

def hitung_profit(buy_threshold, sell_threshold):
    profit = 0
    for i in range(len(data)):
        density = data.iloc[i]["density"]
        lot = data.iloc[i]["lot"]
        if density >= buy_threshold:
            profit += lot
        elif density <= sell_threshold:
            profit -= lot
    return profit

start_bruteforce = time.perf_counter()

bf_profit = float("-inf")
bf_buy = 0
bf_sell = 0

for buy in buy_thresholds:
    for sell in sell_thresholds:
        if sell < buy:
            profit = hitung_profit(buy, sell)
            if profit > bf_profit:
                bf_profit = profit
                bf_buy = buy
                bf_sell = sell

end_bruteforce = time.perf_counter()
waktu_bruteforce = end_bruteforce - start_bruteforce
start_backtracking = time.perf_counter()

bt_profit = float("-inf")
bt_buy = 0
bt_sell = 0

def backtracking(index):
    global bt_profit
    global bt_buy
    global bt_sell

    if index >= len(buy_thresholds):
        return
    buy = buy_thresholds[index]
    for sell in sell_thresholds:
        if sell < buy:
            profit = hitung_profit(buy, sell)
            if profit > bt_profit:
                bt_profit = profit
                bt_buy = buy
                bt_sell = sell

    backtracking(index + 1)

backtracking(0)

end_backtracking = time.perf_counter()
waktu_backtracking = end_backtracking - start_backtracking

print("===== HASIL KNN =====")
print("Akurasi KNN :", round(akurasi * 100, 2), "%")
print("Waktu KNN :", waktu_knn, "detik")

print()

print("===== HASIL BRUTE FORCE =====")
print("Profit Terbaik :", bf_profit)
print("Buy Threshold :", bf_buy)
print("Sell Threshold :", bf_sell)
print("Waktu Eksekusi :", waktu_bruteforce, "detik")

print()

print("===== HASIL BACKTRACKING =====")
print("Profit Terbaik :", bt_profit)
print("Buy Threshold :", bt_buy)
print("Sell Threshold :", bt_sell)
print("Waktu Eksekusi :", waktu_backtracking, "detik")

print()

print("===== PERBANDINGAN =====")

if waktu_bruteforce > waktu_backtracking:
    print("Backtracking lebih cepat dibanding Brute Force")
elif waktu_bruteforce < waktu_backtracking:
    print("Brute Force lebih cepat dibanding Backtracking")
else:
    print("Waktu eksekusi keduanya sama")

print("Akurasi klasifikasi KNN :", round(akurasi * 100, 2), "%")