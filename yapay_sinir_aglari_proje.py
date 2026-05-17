import tkinter as tk
from tkinter import messagebox
import numpy as np
import threading
import time

def giris_tablosu_olustur():
    X = []
    for i in range(32):
        bits = [(i >> (4 - j)) & 1 for j in range(5)]
        X.append(bits)
    return np.array(X, dtype=float)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_turev(x):
    s = sigmoid(x)
    return s * (1.0 - s)

class SinirAgi:
    def __init__(self, ogrenme_hizi: float):
        self.lr = ogrenme_hizi
        np.random.seed(42)
        self.W1 = np.random.randn(5, 32) * 0.5
        self.b1 = np.zeros((1, 32))
        self.W2 = np.random.randn(32, 1) * 0.5
        self.b2 = np.zeros((1, 1))

    def ileri_besle(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def geri_yayil(self, X, Y) -> float:
        cikis = self.ileri_besle(X)
        hata  = cikis - Y
        d2    = hata * sigmoid_turev(self.z2)
        self.W2 -= self.lr * (self.a1.T @ d2) / len(X)
        self.b2 -= self.lr * d2.mean(axis=0, keepdims=True)
        d1    = (d2 @ self.W2.T) * sigmoid_turev(self.z1)
        self.W1 -= self.lr * (X.T @ d1) / len(X)
        self.b1 -= self.lr * d1.mean(axis=0, keepdims=True)
        return float(np.mean(hata ** 2))

    def tahmin_et(self, X) -> np.ndarray:
        return (self.ileri_besle(X) >= 0.5).astype(int)


class Uygulama:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Yapay Sinir Ağları - Kurulum")
        self.root.geometry("400x500")
        self.root.resizable(False, False)
        self.root.configure(bg="#f0f0f0")

        self.X = giris_tablosu_olustur()
        self.Y = np.zeros((32, 1), dtype=float)
        self.cikis_girildi = False

        self.egitim_devam  = False
        self.ag            = None
        self.sonuc_pencere = None
        self.tablo_pencere = None
        self.cikis_entryleri = []

        self._arayuz_olustur()

    def _arayuz_olustur(self):
        self.btn_tablo = tk.Button(
            self.root, text="Doğruluk Tablosunu Aç / Düzenle",
            bg="#6040c0", fg="white", font=("Arial", 11, "bold"),
            relief="flat", cursor="hand2",
            command=self.dogrluk_tablosu_ac
        )
        self.btn_tablo.pack(fill="x", padx=40, pady=(30, 10))

        cerceve = tk.Frame(self.root, bg="#f0f0f0")
        cerceve.pack(pady=10)

        def etiket_ve_giris(parent, metin, varsayilan):
            tk.Label(parent, text=metin, bg="#f0f0f0",
                     font=("Arial", 10)).pack()
            var = tk.StringVar(value=varsayilan)
            e = tk.Entry(parent, textvariable=var, width=14,
                         font=("Arial", 11), justify="center",
                         relief="groove", bd=2)
            e.pack(pady=(2, 10))
            return var

        self.lr_var   = etiket_ve_giris(cerceve, "Öğrenme Hızı:",    "0.8")
        self.epok_var = etiket_ve_giris(cerceve, "Epok Sayısı:",      "10000")
        self.hata_var = etiket_ve_giris(cerceve, "Hedef Hata Oranı:", "0.001")

        self.durum_lbl = tk.Label(self.root, text="",
                                  bg="#f0f0f0", font=("Arial", 9), fg="#555555")
        self.durum_lbl.pack()

        self.btn_egit = tk.Button(
            self.root, text="Eğitimi Başlat",
            bg="#4a7c40", fg="white", font=("Arial", 12, "bold"),
            relief="flat", cursor="hand2", height=2,
            command=self.egitimi_baslat
        )
        self.btn_egit.pack(fill="x", padx=40, pady=(10, 6))

        self.btn_dur = tk.Button(
            self.root, text="Durdur",
            bg="#c04040", fg="white", font=("Arial", 10, "bold"),
            relief="flat", cursor="hand2", state="disabled",
            command=self.egitimi_durdur
        )
        self.btn_dur.pack(fill="x", padx=40, pady=2)

    def dogrluk_tablosu_ac(self):
        if self.tablo_pencere and self.tablo_pencere.winfo_exists():
            self.tablo_pencere.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Doğruluk Tablosu  —  Çıkış Değerlerini Girin")
        win.geometry("500x600")
        win.configure(bg="white")
        self.tablo_pencere = win

        tk.Label(
            win,
            text="Her satır için çıkış değerini girin  (sadece 0 veya 1)",
            bg="#4a3090", fg="white", font=("Arial", 10, "bold"), pady=6
        ).pack(fill="x")

        baslik = tk.Frame(win, bg="#6040c0")
        baslik.pack(fill="x")
        for metin, w in [("Satır", 8), ("Giriş (5 bit)", 18), ("Çıkış (0 / 1)", 16)]:
            tk.Label(baslik, text=metin, fg="white", bg="#6040c0",
                     font=("Courier", 9, "bold"), width=w,
                     anchor="w", padx=4).pack(side="left")

        canvas = tk.Canvas(win, bg="white")
        sb = tk.Scrollbar(win, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)

        ic = tk.Frame(canvas, bg="white")
        canvas.create_window((0, 0), window=ic, anchor="nw")

        renkler = ["#f9f9f9", "#ede8fa"]
        self.cikis_entryleri = []

        for i in range(32):
            bg = renkler[i % 2]
            satir = tk.Frame(ic, bg=bg)
            satir.pack(fill="x", pady=1)

            tk.Label(satir, text=f"{i:02d}", bg=bg,
                     font=("Courier", 10), width=8).pack(side="left")

            giris_str = "".join(str(int(self.X[i, j])) for j in range(5))
            tk.Label(satir, text=giris_str, bg=bg, fg="#3050a0",
                     font=("Courier", 10, "bold"), width=18).pack(side="left")

            mevcut = str(int(self.Y[i, 0])) if self.cikis_girildi else ""
            var = tk.StringVar(value=mevcut)
            e = tk.Entry(satir, textvariable=var, width=6,
                         font=("Courier", 12), relief="groove", bd=1,
                         justify="center", bg="white")
            e.pack(side="left", padx=10)

            def dogrula(sv=var, entry=e):
                val = sv.get()
                if val == "":
                    entry.config(bg="white")
                    return
                if val in ("0", "1"):
                    entry.config(bg="#e8f5e9")
                else:
                    entry.config(bg="#ffe0e0")

            var.trace_add("write", lambda *a, d=dogrula: d())
            self.cikis_entryleri.append(var)

        ic.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))

        alt = tk.Frame(win, bg="#f0f0f0", pady=8)
        alt.pack(fill="x")

        tk.Button(
            alt, text="Hepsini Sıfırla",
            bg="#888888", fg="white", font=("Arial", 10, "bold"),
            relief="flat", cursor="hand2",
            command=self._cikislari_sifirla
        ).pack(side="left", padx=10)

        tk.Button(
            alt, text="✔  Değerleri Kaydet ve Kapat",
            bg="#4a7c40", fg="white", font=("Arial", 11, "bold"),
            relief="flat", cursor="hand2",
            command=lambda: self._cikislari_kaydet_kapat(win)
        ).pack(side="right", padx=10)

    def _cikislari_sifirla(self):
        for var in self.cikis_entryleri:
            var.set("")

    def _cikislari_kaydet_kapat(self, win):
        eksik, gecersiz = [], []
        for i, var in enumerate(self.cikis_entryleri):
            val = var.get()
            if val == "":
                eksik.append(i)
            elif val not in ("0", "1"):
                gecersiz.append(i)

        if eksik:
            messagebox.showwarning("Eksik Veri",
                f"Şu satırlara değer girilmemiş:\n{eksik}")
            return
        if gecersiz:
            messagebox.showerror("Geçersiz Değer",
                f"Şu satırlarda geçersiz değer var:\n{gecersiz}\n\n"
                "Lütfen sadece 0 veya 1 girin.")
            return

        self.Y = np.zeros((32, 1), dtype=float)
        for i, var in enumerate(self.cikis_entryleri):
            self.Y[i, 0] = float(var.get())

        self.cikis_girildi = True
        win.destroy()
        self.tablo_pencere = None
        self.durum_lbl.config(text="✔ Çıkış değerleri kaydedildi.")

    def egitimi_baslat(self):
        if not self.cikis_girildi:
            messagebox.showwarning(
                "Çıkış Değerleri Eksik",
                "Lütfen önce doğruluk tablosunu açıp\n"
                "çıkış değerlerini girin ve kaydedin."
            )
            return

        try:
            lr    = float(self.lr_var.get())
            epok  = int(self.epok_var.get())
            hedef = float(self.hata_var.get())
            assert 0 < lr <= 1 and epok > 0 and 0 < hedef < 1
        except Exception:
            messagebox.showerror(
                "Hata",
                "Geçerli parametreler girin.\n"
                "Öğrenme Hızı: 0–1  |  Epok: pozitif tam sayı  |  Hata: 0–1"
            )
            return

        self.ag = SinirAgi(lr)
        self.egitim_devam = True
        self.btn_egit.config(state="disabled")
        self.btn_dur.config(state="normal")

        threading.Thread(
            target=self._egitim_dongusu, args=(epok, hedef), daemon=True
        ).start()

    def _egitim_dongusu(self, maks_epok, hedef_hata):
        bitis_sebebi = "Epok tamamlandı"
        son_hata = 1.0

        for ep in range(1, maks_epok + 1):
            if not self.egitim_devam:
                bitis_sebebi = "Kullanıcı durdurdu"
                break
            son_hata = self.ag.geri_yayil(self.X, self.Y)
            self.root.after(0, self._durum_guncelle, ep, maks_epok, son_hata)
            if son_hata <= hedef_hata:
                bitis_sebebi = "Hedef hata oranına ulaşıldı"
                break
            time.sleep(0.001)

        self.root.after(0, self._egitim_bitti, bitis_sebebi, son_hata)

    def _durum_guncelle(self, ep, maks, hata):
        self.durum_lbl.config(text=f"Epok: {ep}/{maks}   |   Hata: {hata:.6f}")

    def _egitim_bitti(self, sebep, hata):
        self.egitim_devam = False
        self.btn_egit.config(state="normal")
        self.btn_dur.config(state="disabled")
        self.durum_lbl.config(text=f"✓ Tamamlandı  |  Son Hata: {hata:.6f}")
        self._sonuc_penceresi_ac(sebep, hata)

    def egitimi_durdur(self):
        self.egitim_devam = False

    def _sonuc_penceresi_ac(self, sebep, son_hata):
        if self.sonuc_pencere and self.sonuc_pencere.winfo_exists():
            self.sonuc_pencere.destroy()

        win = tk.Toplevel(self.root)
        win.title("Eğitim Sonucu")
        win.geometry("900x700")
        win.configure(bg="white")
        self.sonuc_pencere = win

        tk.Label(
            win,
            text=f"Bitiş: {sebep}   |   Son MSE: {son_hata:.6f}",
            bg="#3a6a30", fg="white", font=("Arial", 10, "bold"), pady=6
        ).pack(fill="x")

        tab_bar = tk.Frame(win, bg="#ddd")
        tab_bar.pack(fill="x")

        content = tk.Frame(win, bg="white")
        content.pack(fill="both", expand=True)

        tahminler    = self.ag.tahmin_et(self.X)
        dogru_sayisi = int(np.sum(tahminler == self.Y.astype(int)))

        frames = {}
        for isim in ["sonuclar", "w1", "w2", "bias"]:
            frames[isim] = tk.Frame(content, bg="white")

        tab_butonlar = []

        def sekme_goster(isim):
            for f in frames.values():
                f.pack_forget()
            frames[isim].pack(fill="both", expand=True)
            etiket_map = {"sonuclar": "📋", "w1": "W1", "w2": "W2", "bias": "⚙"}
            for btn in tab_butonlar:
                btn.config(relief="sunken" if btn._isim == isim else "raised")

        for etiket, isim in [("📋 Sonuçlar", "sonuclar"), ("W1  Giriş→Gizli", "w1"),
                               ("W2  Gizli→Çıkış", "w2"), ("⚙ Bias Değerleri", "bias")]:
            btn = tk.Button(tab_bar, text=etiket, font=("Arial", 9, "bold"),
                            relief="raised", bd=2, padx=10, pady=4, cursor="hand2",
                            command=lambda n=isim: sekme_goster(n))
            btn._isim = isim
            btn.pack(side="left", padx=2, pady=2)
            tab_butonlar.append(btn)

        self._sekme_sonuclar(frames["sonuclar"], tahminler, dogru_sayisi)
        self._sekme_agirlik(frames["w1"], "W1 — Giriş → Gizli Katman Ağırlıkları  (5 × 32)",
                            self.ag.W1, "#1a3a6a", 5, 32)
        self._sekme_agirlik(frames["w2"], "W2 — Gizli → Çıkış Katmanı Ağırlıkları  (32 × 1)",
                            self.ag.W2, "#3a1a6a", 32, 1)
        self._sekme_bias(frames["bias"])

        sekme_goster("sonuclar")

        tk.Button(
            win,
            text=f"Tümünü TXT Olarak Kaydet  ({dogru_sayisi}/32 doğru)",
            bg="#4a7c40", fg="white", font=("Arial", 11, "bold"),
            relief="flat", cursor="hand2",
            command=lambda: self._txt_kaydet(son_hata, tahminler, dogru_sayisi)
        ).pack(fill="x", padx=30, pady=8)

    def _sekme_sonuclar(self, parent, tahminler, dogru_sayisi):
        baslik = tk.Frame(parent, bg="#4a7c40")
        baslik.pack(fill="x")
        for metin, w in [("Satır", 8), ("Giriş (5 bit)", 16),
                          ("Beklenen", 12), ("Model Çıkışı", 12), ("Sonuç", 10)]:
            tk.Label(baslik, text=metin, fg="white", bg="#4a7c40",
                     font=("Courier", 9, "bold"), width=w,
                     anchor="w", relief="flat").pack(side="left")

        canvas = tk.Canvas(parent, bg="white")
        sb = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)

        ic = tk.Frame(canvas, bg="white")
        canvas.create_window((0, 0), window=ic, anchor="nw")

        renkler = ["#f9f9f9", "#edf5ea"]
        for i in range(32):
            beklenen = int(self.Y[i, 0])
            tahmin   = int(tahminler[i, 0])
            dogru    = beklenen == tahmin
            bg = renkler[i % 2]
            satir = tk.Frame(ic, bg=bg)
            satir.pack(fill="x")
            tk.Label(satir, text=f"{i:02d}", bg=bg,
                     font=("Courier", 9), width=8).pack(side="left")
            giris_str = "".join(str(int(self.X[i, j])) for j in range(5))
            tk.Label(satir, text=giris_str, bg=bg, fg="#3050a0",
                     font=("Courier", 9, "bold"), width=16).pack(side="left")
            tk.Label(satir, text=str(beklenen), bg=bg,
                     font=("Courier", 11), width=12, anchor="center").pack(side="left")
            renk = "#226622" if dogru else "#aa2222"
            tk.Label(satir, text=str(tahmin), bg=bg, fg=renk,
                     font=("Courier", 11, "bold"), width=12,
                     anchor="center").pack(side="left")
            tk.Label(satir, text="✓" if dogru else "✗", bg=bg, fg=renk,
                     font=("Arial", 11, "bold"), width=10).pack(side="left")

        ic.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))

    def _sekme_agirlik(self, parent, baslik_metin, W, renk, satirlar, sutunlar):
        tk.Label(parent, text=baslik_metin, bg=renk, fg="white",
                 font=("Arial", 9, "bold"), pady=4).pack(fill="x")

        canvas = tk.Canvas(parent, bg="white")
        sb_y = tk.Scrollbar(parent, orient="vertical",   command=canvas.yview)
        sb_x = tk.Scrollbar(parent, orient="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=sb_y.set, xscrollcommand=sb_x.set)
        sb_y.pack(side="right",  fill="y")
        sb_x.pack(side="bottom", fill="x")
        canvas.pack(fill="both", expand=True)

        ic = tk.Frame(canvas, bg="white")
        canvas.create_window((0, 0), window=ic, anchor="nw")

        baslik_satir = tk.Frame(ic, bg=renk)
        baslik_satir.pack(fill="x")
        tk.Label(baslik_satir, text="", bg=renk, width=5,
                 font=("Courier", 8)).pack(side="left")
        for j in range(sutunlar):
            tk.Label(baslik_satir, text=f"n{j}", bg=renk, fg="white",
                     font=("Courier", 8, "bold"), width=9,
                     relief="flat").pack(side="left")

        satir_renkler = ["#f7f7f7", "#eef0ff"]
        for i in range(satirlar):
            satir = tk.Frame(ic, bg=satir_renkler[i % 2])
            satir.pack(fill="x")
            tk.Label(satir, text=f"n{i}", bg=satir_renkler[i % 2],
                     fg=renk, font=("Courier", 8, "bold"), width=5).pack(side="left")
            for j in range(sutunlar):
                val = W[i, j]
                fg = "#cc0000" if val < 0 else "#006600"
                tk.Label(satir, text=f"{val:+.4f}", bg=satir_renkler[i % 2],
                         fg=fg, font=("Courier", 8), width=9).pack(side="left")

        ic.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))

    def _sekme_bias(self, parent):
        canvas = tk.Canvas(parent, bg="white")
        sb = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)

        ic = tk.Frame(canvas, bg="white")
        canvas.create_window((0, 0), window=ic, anchor="nw")

        for baslik_metin, b_arr, renk, adet in [
            ("b1 — Gizli Katman Bias Değerleri  (1 × 32)", self.ag.b1[0], "#1a3a6a", 32),
            ("b2 — Çıkış Katmanı Bias Değeri  (1 × 1)",   self.ag.b2[0], "#3a1a6a", 1),
        ]:
            tk.Label(ic, text=baslik_metin, bg=renk, fg="white",
                     font=("Arial", 9, "bold"), pady=4).pack(fill="x", pady=(10, 0))

            satir_frame = tk.Frame(ic, bg="white")
            satir_frame.pack(fill="x", padx=6, pady=4)

            cols = 8 if adet == 32 else 1
            for j in range(adet):
                val = b_arr[j]
                fg = "#cc0000" if val < 0 else "#006600"
                hucre = tk.Frame(satir_frame, relief="groove", bd=1, bg="#f7f7ff")
                hucre.grid(row=j // cols, column=j % cols, padx=2, pady=2, ipadx=4, ipady=2)
                tk.Label(hucre, text=f"b{j}", bg="#f7f7ff",
                         font=("Courier", 7, "bold"), fg=renk).pack()
                tk.Label(hucre, text=f"{val:+.4f}", bg="#f7f7ff",
                         font=("Courier", 8), fg=fg).pack()

        ic.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))

    def _txt_kaydet(self, son_hata, tahminler, dogru_sayisi):
        from datetime import datetime
        dosya = "sinir_agi_sonuclari.txt"

        sep1 = "=" * 80
        sep2 = "-" * 60

        satirlar = [
            sep1,
            "YAPAY SİNİR AĞLARI - EĞİTİM SONUÇLARI",
            f"Tarih/Saat    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Mimari        : 5 -> 32 (gizli) -> 1 (cikis)",
            f"Öğrenme Hızı  : {self.lr_var.get()}",
            f"Epok Sayısı   : {self.epok_var.get()}",
            f"Hedef Hata    : {self.hata_var.get()}",
            f"Son MSE Hata  : {son_hata:.8f}",
            f"Doğruluk      : {dogru_sayisi}/32 ({dogru_sayisi/32*100:.1f}%)",
            sep1, "",
            "TAHMIN SONUÇLARI",
            sep2,
            f"{'Satır':>5}  {'Giriş':>7}  {'Beklenen':>10}  {'Model':>10}  {'Sonuç':>7}",
            sep2,
        ]

        for i in range(32):
            giris    = "".join(str(int(self.X[i, j])) for j in range(5))
            beklenen = int(self.Y[i, 0])
            tahmin   = int(tahminler[i, 0])
            sonuc    = "DOGRU" if beklenen == tahmin else "YANLIS"
            satirlar.append(
                f"{i:>5}  {giris:>7}  {beklenen:>10}  {tahmin:>10}  {sonuc:>7}"
            )

        satirlar += ["", sep2,
                     f"Toplam Doğruluk: {dogru_sayisi}/32  ({dogru_sayisi/32*100:.1f}%)",
                     "", sep1, ""]

        def matris_yazdir(baslik, W, satirlar_adet, sutunlar_adet):
            blok = [baslik, sep2]
            blok.append("       " + "".join(f"{'n'+str(j):>10}" for j in range(sutunlar_adet)))
            blok.append(sep2)
            for i in range(satirlar_adet):
                blok.append(f"  n{i:<4}" + "".join(f"{W[i,j]:>+10.5f}" for j in range(sutunlar_adet)))
            blok.append("")
            return blok

        satirlar += matris_yazdir(
            "W1 — GIRIS -> GIZLI KATMAN AGIRLIKLARI  (5 x 32)",
            self.ag.W1, 5, 32
        )
        satirlar += [sep1, ""]

        satirlar += matris_yazdir(
            "W2 — GIZLI -> CIKIS KATMANI AGIRLIKLARI  (32 x 1)",
            self.ag.W2, 32, 1
        )
        satirlar += [sep1, ""]

        satirlar.append("b1 — GIZLI KATMAN BIAS DEGERLERI  (1 x 32)")
        satirlar.append(sep2)
        for k in range(0, 32, 8):
            satirlar.append("  " + "  ".join(
                f"b{j}={self.ag.b1[0,j]:+.5f}" for j in range(k, min(k+8, 32))
            ))

        satirlar += ["", sep2, ""]
        satirlar.append("b2 — CIKIS KATMANI BIAS DEGERI  (1 x 1)")
        satirlar.append(sep2)
        satirlar.append(f"  b0={self.ag.b2[0,0]:+.5f}")
        satirlar += ["", sep1]

        with open(dosya, "w", encoding="utf-8") as f:
            f.write("\n".join(satirlar))

        messagebox.showinfo(
            "Kaydedildi",
            f"'{dosya}' dosyasına kaydedildi.\n"
            f"Doğruluk: {dogru_sayisi}/32 ({dogru_sayisi/32*100:.1f}%)\n\n"
            "Dosya içeriği:\n"
            "• Tahmin sonuçları\n"
            "• W1 ağırlık matrisi  (5×32)\n"
            "• W2 ağırlık matrisi  (32×1)\n"
            "• b1 ve b2 bias değerleri"
        )


if __name__ == "__main__":
    root = tk.Tk()
    Uygulama(root)
    root.mainloop()
