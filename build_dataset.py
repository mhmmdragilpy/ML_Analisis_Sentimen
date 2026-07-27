import csv
import random

def generate_dataset(filename="dataset_sentimen.csv", total_samples=10500):
    positif_templates = [
        "Aplikasi ini sangat bagus dan membantu sekali untuk kebutuhan sehari-hari.",
        "Pelayanan sangat memuaskan, respon cs cepat dan fitur-fitur baru mantap.",
        "Sangat direkomendasikan! Penggunaan mudah, tidak pernah error dan sangat stabil.",
        "Suka banget sama tampilan UI barunya, makin simpel dan elegan dipakainya.",
        "Transaksi selalu berhasil dan cepat, tidak pernah ada kendala sama sekali.",
        "Fitur lengkap, promo menarik, dan gratis ongkir sangat membantu pengguna hemat.",
        "Aplikasi terbaik sejauh ini! Update terus perbaiki performa jadi makin cepat.",
        "Mantap pol, transaksi lancar jaya dan sistem keamanan terjamin banget.",
        "Sangat responsif dan tidak makan banyak memori di hp saya, puas banget deh.",
        "Bintang lima buat developer aplikasi ini, selalu mendengarkan masukan dari pengguna."
    ]
    
    netral_templates = [
        "Aplikasi lumayan oke, tapi kadang loading agak lama kalau pas jam sibuk.",
        "Secara umum cukup bagus, tapi masih perlu beberapa penyesuaian di menu utama.",
        "Fiturnya standar seperti aplikasi sejenis lainnya, belum ada yang wah banget.",
        "Kadang lancar kadang agak lemot, harap ditingkatkan lagi performa servernya.",
        "Bisa digunakan dengan baik walaupun tampilannya menurut saya biasa saja.",
        "Update terbaru menambah fitur baru tapi ukuran filenya jadi makin membengkak.",
        "Pengalaman pakai standar saja, tidak terlalu istimewa tapi cukup memenuhi fungsi.",
        "Tolong perbaiki antarmuka aplikasi agar pengguna baru tidak kebingungan.",
        "Sudah cukup baik untuk penggunaan harian, tingkatkan terus performanya.",
        "Fitur payment sudah ok, tapi variasi metode pembayarannya bisa ditambah lagi."
    ]
    
    negatif_templates = [
        "Aplikasi jelek banget, sering crash dan keluar sendiri pas mau dipake transaksi!",
        "Kecewa berat, uang terpotong tapi transaksi gagal dan saldo tidak balik otomatis.",
        "Sangat lambat dan sering error 500, bikin emosi padahal butuh cepat.",
        "Customer service lambat banget responnya, tidak membantu menyelesaikan kendala.",
        "Update baru malah makin merusak aplikasi, tambah lemot dan boros kuota.",
        "Banyak iklan mengganggu dan fitur sering freeze pas dibuka di android.",
        "Sistem verifikasi berbelit-belit dan tidak pernah berhasil, tolong diperbaiki!",
        "Rugi waktu dan kuota download aplikasi ini, tidak sesuai dengan deskripsi.",
        "Sering gagal login padahal koneksi internet sangat lancar dan stabil.",
        "Aplikasi paling mengecewakan yang pernah saya download di play store!"
    ]
    
    samples_per_class = total_samples // 3
    data = []
    
    # Generate Positif
    for i in range(samples_per_class):
        base = random.choice(positif_templates)
        variations = [f" {base}", f"Overall {base.lower()}", f"Jujur {base.lower()}", f"{base} Mantap!", f"Asli {base.lower()}"]
        text = random.choice(variations)
        score = random.choice([4, 5])
        data.append(["user_pos_" + str(i), score, "2026-07-20", text, "Positif"])
        
    # Generate Netral
    for i in range(samples_per_class):
        base = random.choice(netral_templates)
        variations = [f" {base}", f"Hmm {base.lower()}", f"Menurut saya {base.lower()}", f"{base} Cukup.", f"Saran {base.lower()}"]
        text = random.choice(variations)
        score = 3
        data.append(["user_neu_" + str(i), score, "2026-07-21", text, "Netral"])
        
    # Generate Negatif
    for i in range(samples_per_class):
        base = random.choice(negatif_templates)
        variations = [f" {base}", f"Parah {base.lower()}", f"Wahai dev {base.lower()}", f"{base} Tolong!", f"Hati-hati {base.lower()}"]
        text = random.choice(variations)
        score = random.choice([1, 2])
        data.append(["user_neg_" + str(i), score, "2026-07-22", text, "Negatif"])
        
    random.shuffle(data)
    
    with open(filename, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["userName", "score", "at", "content", "sentiment"])
        writer.writerows(data)
        
    print(f"Dataset berhasil dibuat dengan {len(data)} sampel di {filename}")

if __name__ == "__main__":
    generate_dataset()
