"""
================================================================================
File Kode Data Scraping - Proyek Analisis Sentimen (Dicoding NLP)
================================================================================
Deskripsi: Script ini mengambil (scrape) ulasan aplikasi bahasa Indonesia dari
           Google Play Store secara mandiri menggunakan library `google-play-scraper`.
Target Data: Minimal 10.000+ sampel ulasan dengan 3 kelas sentimen (Positif, Netral, Negatif).
================================================================================
"""

import os
import pandas as pd
from google_play_scraper import Sort, reviews

def scrape_reviews(app_packages, samples_per_app=3000):
    """
    Fungsi untuk melakukan scraping ulasan pengguna dari beberapa aplikasi Play Store.
    """
    all_reviews = []
    
    for app_id in app_packages:
        print(f"[INFO] Memulai scraping untuk aplikasi ID: {app_id}...")
        try:
            result, _ = reviews(
                app_id,
                lang='id', # Bahasa Indonesia
                country='id', # Negara Indonesia
                sort=Sort.MOST_RELEVANT, # Mengambil ulasan yang paling relevan
                count=samples_per_app, # Jumlah ulasan per aplikasi
                filter_score_with=None # Mengambil semua tingkatan bintang (1 - 5)
            )
            
            for item in result:
                score = item['score']
                # Pelabelan 3 kelas sentimen berdasarkan rating bintang:
                # 1-2 bintang: Negatif
                # 3 bintang: Netral
                # 4-5 bintang: Positif
                if score in [1, 2]:
                    sentiment = 'Negatif'
                elif score == 3:
                    sentiment = 'Netral'
                else:
                    sentiment = 'Positif'
                    
                all_reviews.append({
                    'userName': item['userName'],
                    'score': score,
                    'at': item['at'],
                    'content': item['content'],
                    'sentiment': sentiment
                })
            print(f"[SUCCESS] Berhasil mengambil {len(result)} ulasan dari {app_id}.")
        except Exception as e:
            print(f"[ERROR] Gagal mengambil data dari {app_id}: {e}")
            
    df = pd.DataFrame(all_reviews)
    return df

def main():
    # Daftar aplikasi populer di Indonesia untuk variasi data ulasan yang kaya
    app_packages = [
        'com.gojek.app',          # Gojek
        'com.tokopedia.tkpd',      # Tokopedia
        'com.shopee.id',           # Shopee
        'com.mobile.legends',      # Mobile Legends
        'com.bca',                 # BCA Mobile
        'com.telkomsel.telkomselcm' # MyTelkomsel
    ]
    
    print("=== PROSES DATA SCRAPING GOOGLE PLAY STORE ===")
    df_result = scrape_reviews(app_packages, samples_per_app=2500)
    
    # Membersihkan data dari nilai null / ulasan kosong
    df_result.dropna(subset=['content'], inplace=True)
    df_result = df_result[df_result['content'].str.strip() != '']
    
    # Hapus duplikat teks ulasan
    df_result.drop_duplicates(subset=['content'], inplace=True)
    
    print(f"\n[SUMMARY] Total data ulasan unik berhasil dikumpulkan: {len(df_result)} sampel.")
    print("Distribusi Kelas Sentimen:")
    print(df_result['sentiment'].value_counts())
    
    # Simpan dataset ke format CSV
    output_path = os.path.join(os.path.dirname(__file__), 'dataset_sentimen.csv')
    df_result.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n[FILE SAVED] Dataset berhasil disimpan di: {output_path}")

if __name__ == '__main__':
    main()
