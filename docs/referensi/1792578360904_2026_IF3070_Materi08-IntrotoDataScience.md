

IF3070 Dasar Inteligensi Artifisial
## Institut Teknologi Bandung
Introduction to Data Science
Semester I TA 2026/2027

## Outline
•Review:
•What is AI
•Intelligent Agent: PEAS, Property of Task Environment
•Local Search
•Adversarial Search
•Constraints Satisfaction Problem (CSP)
•Introduction to Knowledge Based Systems (KBS)
•Rule Based Systems (RBS)
•Introduction to Learning and Supervised Learning
•Introduction to Data Science
## 2

## Definisi Data Science
•Data science adalah bidang
studi yang berfokus pada
pemahaman, analisis, dan
pengambilan keputusan
berdasarkan data.
•Data science menggabungkan
berbagai disiplin ilmu, termasuk
statistika, matematika, komputer,
dan pengetahuan domain, untuk
menggali wawasan berharga
dari data dan memecahkan
masalah yang kompleks
## 3

## Tujuan Task
## 01
## Descriptive:
Menjelaskan keadaan bisnis saat ini melalui data historis.
## 02
## Diagnostic:
Menjelaskan mengapa suatu masalah terjadi dengan melihat data
historis.
## 03
## Predictive:
Memproyeksikan atau memprediksi hasil masa depan
berdasarkan data historis.
## 04
## Prescriptive:
Menggunakan hasil analitik prediktif dan pengetahuan lain
dengan menyarankan upaya terbaik di masa depan.
## 4

## Tujuan Task
## 5
## Apakah
terjadi
kebocoran
pipa atau
tidak saat ini?
## Apa
penyebab
kebocoran
pipa saat ini?
Apakah akan
terjadi
kebocoran
pipa minggu
depan?
Bagaimana supaya
tidak terjadi
kebocoran pipa
minggu depan
## Menentukan
## Tujuan Task

## Perlu Metodologi Pengembangan
Pengembangan Sistem AI berdasar data
## ≠
Data + Machine Learning (ML) Algorithms
## Metodologi Pengembangan:
Metoda iterative yang dipakai untuk menyelesaikan masalah
dengan menggunakan data science melalui urutan langkah
yang ditentukan
## 6

## Jenis Metodologi Data Science
## 7
- Metodologi kegiatan Teknis
Kegiatan Data Science dianggap sebagai kegiatan teknis di
bidang Teknologi Informasi ataupun Pengolahan data
- Metodologi kegiatan bisnis
Kegiatan Data Science dianggap sebagai kegiatan bisnis yang
terkait dengan penyelesaian suatu masalah organisasi
menggunakan pendekatan data

## Metodologi Teknis
Kegiatan DS/AI dianggap
## Kegiatan Teknikal
## 8
Knowledge Discovery and Data Mining (KDD)
https:/ /www.kdnuggets.com/gpspubs/aimag-kdd-overview-1996-Fayyad.pdf
SEMMA dari SAS Institute
https://documentation.sas.com/?docsetId=emref&docsetTarget=n061
bzurmej4j3n1jnj8bbjjm1a2.htm&docsetVersion=14.3&locale=en

## Metodologi Bisnis
## 9
## CRISP-DM
IBM Data Science Methodology
https:/ /document at ion.sas.c om/?docsetId=emref&docsetTa
rget=n061bzurmej4j3n1jnj8bbjjm1a2.htm&docsetVersion=1
## 4.3&locale=en
https:/ /www.slideshare.net /
JohnBRollinsPhD/ foundat ional-methodology-for-dat a-science
## Microsoft’s Team Data Science Process
https:/ /docs .microsoft .com/en-us/azure
/machine-learning/t eam-dat a-science-process/ overview

## Metodologi Data Science
Bagaimana di
## Indonesia?
## 10
Standard Kompetensi Kerja Nasional (SKKNI):
KepMen Ketenagakerjaan No 299 thn 2020

## Data Scientist
Mengembangkan model terbaik
dari data untuk menjawab
permasalahan bisnis
Siapa yang terlibat dalam Kegiatan Data Science
## 11
## Data Engineer
Menyiapkan (big) data untuk diolah/
dimodelkan
## Data Analyst
Menganalisis/ mencari insight dari data
(dan menampilkannya dalam dashboard)
## Project/ Product Manager
Mengelola projek/ produk berbasis
data.
## Domain Expert
Memberi arahan tentang domain
permasalahan
IT People
Menyiapkan infrastruktur IT (terutama
deployment)

Kompetensi (Minimal) bagi seorang Data Scientist
## 12
## TUGAS
Menganalisis & mengembangkan model pengetahuan terbaik dari data
## LEVEL KKNI 7
## KODE UNITJUDUL UNIT KOMPETENSI
## J.62DMI00.001.1
## Menentukan Objektif Bisnis
## J.62DMI00.002.1
Menentukan Tujuan Teknis DS
## J.62DMI00.005.1
## Menelaah Data
## J.62DMI00.006.1
## Memvalidasi Data
## J.62DMI00.007.1
## Menentukan Objek Data
## J.62DMI00.008.1
## Membersihkan Data
## J.62DMI00.009.1
## Mengkonstruksi Data
## J.62DMI00.012.1
## Membangun Skenario Model
J.62DMI00.013.1Membangun Model
J.62DMI00.014.1Mengevaluasi Hasil Pemodelan
## J.62DMI00.015.1
## Melakukan Proses Review Pemodelan

Kompetensi (Minimal) bagi seorang Data Analyst
## 13
## TUGAS
Membantu Data Scientist dalam mengembangkan pengetahuan, pola,
dan insight dari data
## LEVEL KKNI 6
## KODE UNITJUDUL UNIT KOMPETENSI
J.62DMI00.004.1Mengumpulkan Data
## J.62DMI00.005.1
## Menelaah Data
J.62DMI00.006.1Memvalidasi Data
J.62DMI00.007.1Menentukan Objek Data
J.62DMI00.008.1Membersihkan Data
J.62DMI00.009.1Mengkonstruksi Data
J.62DMI00.010.1Menentukan Label data
J.62DMI00.013.1Membangun Model
J.62DMI00.014.1Mengevaluasi Hasil Pemodelan

## Langkah
## Pengembangan
Aplikasi dengan
## Data Science

## 15

## 1. Business Understanding: Menentukan Masalah Bisnis
## 16
## Kasus: Kegagalan Kredit
westonlegal.com
## Problem
Bagaimana menurunkan NPL suatu bank?
## Pertanyaan
Bagaimana memperbaiki perhitungan Credit score
Measurable outcomes
% Penurunan kredit gagal bayar

## Business Understanding:
## Determine Business Objectives
## 17
## Output
## Background
Mencari informasi mengenai situasi bisnis dari klien di awal
proyek.
Business ObjectivesDeskripsikan tujuan utama dari klien dari perspektif bisnis. Selain itu
biasanya terdapat tujuan/goal lain yang ingin dicapai oleh klien.
Business Success CriteriaMendeskripsikan kriteria keberhasilan dari proyek yang dilihat dari
perspektif bisnis
## Tujuan
memahami secara menyeluruh, dari perspektif bisnis, apa yang benar-benar ingin
dicapai oleh klien.
mengungkap faktor-faktor penting, yang dapat mempengaruhi hasil proyek.

## Business Understanding: Assess
## Situation
●Bagian ini mendetailkan secara lebih rinci mengenai sumber daya, kendala, asumsi dan faktor
lain yang harus dipertimbangkan dalam menentukan goal dari proyek data science.
## Output:
Inventory of Resources
Membuat list dari semua sumber daya yang tersedia,
termasuk di dalamnya expert, data, software dan
computing resource
Requirements, assumptions and
constraints
Membuat list dari semua kebutuhan, asumsi dan
kendala yang mungkin  dalam sebuah proyek data
science.
Risks and contingencies
Membuat list dari semua resiko yang mungkin terjadi
dalam pelaksanaan proyek, yang bisa membuat proyek
tertunda atau bahkan gagal
## Terminology
Mengumpulkan semua terminologi yang relevan dalam
proyek: bisa berupa terminologi bisnis atau terminologi
data science/mining
Costs and benefits
Membuat analisis cost-benefit dari proyek
## 18

## Business Understanding:
## Determine Data Science Goals
•Business goal menyatakan tujuan dalam terminologi bisnis. Sedangkan data science
goal menyatakan tujuan proyek dalam istilah teknis. Misalnya,tujuan bisnis bisa berupa
"Meningkatkan penjualan katalog ke pelanggan yang sudah ada”. Sedangkan data
science goal bisa berupa: “Memprediksi berapa banyak widget yang akan dibeli oleh
pelanggan, dengan melihat histori pembelian mereka selama tiga tahun terakhir,
informasi demografis (umur, gaji, kota, dll.) dan harga barang tersebut.”
## Output:
Data Science GoalsMendeskripsikan output yang ingin dicapai dari proyek, yang
mendukung pencapaian tujuan bisnis (business objectives), termasuk
pendekatan yang diambil (klasifikasi, regresi, clustering, prediksi, dll)
## Data Science Success
## Criteria
Mendefinisikan kriteria keberhasilan dari proyek dalam istilah
teknis. Sebagai contoh: penggunaan metric evaluasi yang
sering digunakan dalam klasifikasi/regresi
## 19

Regresi/Estimasi:
Memprediksi nilai kontinyu
dari kasus
•Prediksi harga rumah berdasar
karakteristik tertentu
•Prediksi harga saham besok
•Prediksi kolektibilitas suatu
pinjaman
•Prediksi kebangkrutan suatu
perusahaan di tahun depan
## Klasifikasi:
Memprediksi kelas/
kategori dari kasus
•Segmentasi nasabah perbankan
•Pengelompokkan pasien yang
mirip kasusnya
## Klastering:
Mengelompokkan kasus
berdasar kemiripan
•Root Mean Squared Error (RMSE)
•Mean Absolute Error (MAE), dll
•Recall, Precision
•F1 Score, dll
•Silhouette Score
•Davies-Bouldin Index (DBI), dll
## 20

## Business Understanding: Produce
## Project Plan
•Menjelaskan rencana yang akan dilakukan untuk mencapai data science goal dan
business goal. Rencana tersebut termasuk langkah-langkah yang dilakukan selama
proyek berlangsung termasuk di dalamnya pemilihan teknik dan tools yang akan
dipakai.
## Output:
Project PlanMembuat list tahapan pelaksanaan proyek dengan durasinya, sumber
daya yang diperlukan, input, output dan dependensi dari tiap
tahapan.
Initial Assessment of
Tools and Techniques
Asesmen awal dari Teknik dan tools yang akan digunakan
dalam proyek.
## 21

Hitung Biaya Implementasi AI
## 22
## Biaya Pengembangan
•Tim pengembang,
konsultan/outsource, waktu
dari tim internal
## Biaya Infrastruktur
•Hardware pendukung proyek
(server baru, sewa cloud
computing, biaya storage, dll)
## Biaya Perangkat Lunak
(lisensi software &
tools)
## Biaya Data
## (pengumpulan,
pembersihan,
pengolahan dan
pelabelan data)
## Biaya Pembangunan
(pelatihan) Model AI
Biaya implementasi dan
deployment
Biaya pemeliharaan
(model AI, infrastruktur,
monitoring &
troubleshooting)
Biaya pelatihan
pengguna
Biaya regulasi dan
kepatuhan
Biaya penonaktifan /
penggantian

## Analisis Manfaat Non Finansial
## 23
## Kecepatan
pengambilan
keputusan
•AI dapat membantu
Perusahaan dalam
membuat
Keputusan lebih
cepat
## Inovasi
•Implementasi AI
mungkin membuka
jalan bagi inovasi
lebih lanjut
## Pengalaman
pelanggan yang lebih
baik
•Meskipun sulit
diukur langsung,
pengalaman
pelanggan yg lebih
baik dapat
berkontribusi scr
jangka panjang

## Analisis Risiko
## 24
## Risiko Teknis
•Model AI bisa
tidak akurat/tidak
tepat
•Model perlu
pembaruan dan
pemeliharaan
agar tetap relevan
•Risiko keamanan
sistem dan
manipulasi data
## Risiko Data
•Data yang salah
atau bias
menghasilkan
Keputusan yang
salah
•Potensi
pelanggaran
privasi dan
kebocoran data
sensitive
•Kepatuhan
regulasi
## Risiko Operasional
•Kegagalan
infrastruktur
dapat
mengganggu
operasi
•Risiko kegagalan
saat integrasi AI
dengan sistem
lain
•Risiko operasional
jika pengguna
tidak dilatih
dengan baik
## Risiko Etika
•AI bisa
memperkuat
ketidakadilan jika
ada bias pada
model
•Sulit menjelaskan
cara AI membuat
## Keputusan (black
box)
•Siapa yang
bertanggung
jawab atas
keputusan

Sumber: https://open.sap.com/courses/ds3
## 25

•Collect Initial Data or acquire the data and its access to the data
listed in the projects resources. Collecting initial data also means you
need to have a checklist of the dataset you have acquired, the
dataset location, the methods to acquire the datasets, and record any
problems encountered and any solutions to the problems for the other
users or project members to be aware of.
## Collect Initial Data
•Describe Data by examining the properties of the data acquired,
provide a description report regarding the format of the data, quantity
of data and even the records and fields in each table or datasets.
## Describe Data
•Explore Data by using data science questions that can be quickly
answered through querying, visualization, and reporting or summary
report. In this stage, you will be able to find your first or initial
hypothesis and their impact on the project.
## Explore Data
•Verify Data Quality by examining if the data is complete. If the data
has errors or are there missing values and if there is, what is the
percentage of the missing values versus the overall data obtained.
## Verify Data Quality
## 26

## Menentukan Kebutuhan Data
-Menentukan kebutuhan data adalah proses mengidentifikasi dan
mendokumentasikan data yang dibutuhkan untuk melatih model AI yang
disesuaikan dengan permasalahan bisnis yang sudah diketahui pada proses
sebelumnya.
-Kebutuhan data tergantung pada:
-Task pemodelan data science yang akan dilakukan (ditentukan pada langkah
business understanding)
-Domain permasalahan dapat menentukan apakah kebutuhan datanya berupa
data terstruktur atau tidak terstruktur
-Kompleksitas permasalahan atau model yang dibangun
## 27

-Klasifikasi :
Membutuhkan data berlabel dengan labelnya berupa kelas yang
akan diprediksi
-Regresi:
Membutuhkan data berlabel dengan labelnya berupa nilai
sebenarnya dari data
-Clustering:Membutuhkan data tidak berlabel
## 28

## Data Terstruktur
Terdapat dua jenis informasi mengenai data adalah:
1.Informasi yang menjelaskan struktur data, seperti entitas, atribut, dan relasi.
Informasi ini biasanya dinyatakan dalam bentuk grafik seperti Entity-Relationship
Diagrams(E-RD).
-   Informasi yang menggambarkan aturan atau batasan yang dapat menjaga integritas
data.
Biasanya disebut aturan bisnis (business rules), batasan-batasan ini harus dituangkan
dalam data dictionary/directory (atau repository) suatu organisasi.
## 29

ContohStructuredDataset:
## Automobile Dataset
## 30
http://archive.ics.uci.edu/ml/datasets/Automobile
205 data objects =
205 rows
26 columns
Predict pricebased on 25 attributes of
automobile data

Automobile Dataset: Attributes (categorical, integer, real)
## Attribute:          Attribute Range:
- symboling: -3, -2, -1, 0, 1, 2, 3.
- normalized-losses:continuous from 65 to 256.
- make:alfa-romero, audi, bmw, chevrolet, dodge, honda, isuzu,
jaguar, mazda, mercedes-benz, mercury, mitsubishi, nissan, peugot,
plymouth, porsche, renault, saab, subaru, toyota, volkswagen, volvo
- fuel-type: diesel, gas.
- aspiration: std, turbo.
- num-of-doors: four, two.
- body-style: hardtop, wagon, sedan, hatchback, convertible.
- drive-wheels: 4wd, fwd, rwd.
- engine-location: front, rear.
- wheel-base: continuous from 86.6 120.9.
## 31
- length: continuous from 141.1 to 208.1.
- width: continuous from 60.3 to 72.3.
- height:continuous from 47.8 to 59.8.
- curb-weight:continuous from 1488 to 4066.
- engine-type:dohc, dohcv, l, ohc, ohcf, ohcv, rotor.
- num-of-cylinders:eight, five, four, six, three, twelve, two.
- engine-size:continuous from 61 to 326.
- fuel-system: 1bbl, 2bbl, 4bbl, idi, mfi, mpfi, spdi, spfi.
- bore:continuous from 2.54 to 3.94.
- stroke:continuous from 2.07 to 4.17.
- compression-ratio: continuous from 7 to 23.
- horsepower:continuous from 48 to 288.
- Peak-rpm: continuous from 4150 to 6600.
- city-mpg: continuous from 13 to 49.
- highway-mpg:continuous from 16 to 54.
- Price: continuous from 5118 to 45400.

Contoh UnstructuredDataset:
YouTube Spam
## 32
https://archiv e.ics.uci.edu/ml/datasets/YouTube+Spam+Collection

YouTube Spam Dataset: Attributes & Data (csv)
## 33
## COMMENT_ID,AUTHOR,DATE,CONTENT,CLASS
z12pgdhovmrktzm3i23es5d5junftft3f,lekanaVEVO1,2014-07-22T15:27:50,i love this so much. AND also I Generate Free Leads on Auto
Pilot &amp; You Can  Too! http://www.MyLeaderGate.com/moretraffic,1
z13yx345uxepetggz04ci5rjcxeohzlrtf4,Pyunghee,2014-07-27T01:57:16,http://www.billboard.com/articles/columns/pop-
shop/6174122/fan-army-face-off-round-3 Vote for SONES please....we're against vips....please help us.. &gt;.&lt;,1
## ...
z12cdlswetvnejcri04cex0jfwy2u3tzj54,Rafi Hossain,2015-06-05T19:55:08,Honestly speaking except taylor swift and adele i don't lile
any of the  modern day singers. But i must say whenever i hear this song i feel  goosebumps. Its quite inspiring!! Thanks miss Perry!,0
z120e5uautvcuper304ccf4bjrjugdpbwrc0k,moaz adnan,2015-06-05T20:01:23,who is going to reach the billion first : katy or taylor ?,0

## Sumber Data
## 34

## Metode Pengumpulan Data
1.Pengambilan data secara manual
2.Pengambilan data melalui API, contoh melalui API Kaggle atau
## Twitter
3.Pengambilan data melalui web scraping
4.Pengambilan data melalui akses langsung ke basis data relasional
yang ada.
## 35

## Tujuan Pemahaman Data
•Memahami isi data
•Menguji kualitas data
•Memastikan jumlah data
•Menemukan insight awal
## 36

## Proses Pemahaman Data
1.Mendeskripsikan data
2.Melakukan analisis untuk memastikan kualitas
data
3.Melakukan eksplorasi data
## 37

## Proses Pemahaman Data:
## Mendeskripsikan Data
•Karakteristik Utama yang dideskripsikan:
a.Sumber data
•Basis data lembaga
•Artikel berita, dll
b.Ukuran
•Jumlah instan
•Jumlah atribut dan apa saja atributnya
c.Mengidentifikasi Tipe Data dari Atribut Data
•Tipe atribut
•Nilai atribut: value range(untuk numerik) atau value set (untuk nominal)
d.Statistik Deskriptif: Perhitungan statistik dasar (mean, variance, dll)
## 38

Mengidentifikasi Tipe Data dari setiap Atribut/Fitur
Tujuan mengidentifikasi tipe data dari fitur:
○Menjelaskan karakteristik sebuah fitur
○Menetapkan analisis statistik yang tepat untuk fitur tersebut.
Tipe Data sebuah fitur (Stanley Smith Stevens, 1940):
●Nominal
●Ordinal
●Interval
●Rasio
## 39

Tipe Data Fitur (Skala Pengukuran)
KategoriType DataKarakteristikContoh Fitur
## Kualitatif
## Nominal
Tidak ada urutan dari kategori.
●Jenis kelamin
●Golongan darah
●Agama/ Kepercayaan
## Ordinal
Kategori memiliki urutan tetapi jarak antar
data tidak bermakna.
●Nilai(A-E)
●Status Sosial-Ekonomi
●Tingkat pendidikan
●Tingkat persetujuan
●Skala Likert.
## Kuantitatif
## Interval
Memiliki urutan, jarak antara dua nilai
bermakna. Nilai nol tidak menyatakan
ketiadaan, tapi hanya berupa salah satu
nilai dari rentang nilai yang ada
●Tahun
●Skor test IQ
●Likert scale
## Ratio
Memiliki semua karakteristik data interval
dengan nilai “nol” berarti “tidak ada”.
●Tinggi objek
●Panjang benda
●Berat objek
## 40

## Contoh Data Task Klasifikasi
x = variabel independeny = variabel dependen / target / label
Pada task klasifikasi, label merupakan variabel kategorikal
Contoh kasus:
Memprediksi spesies bunga iris (kolom label: species)
apakah:
-Iris-setosa,
-Iris-versicolor, atau
-Iris-virginica
berdasarkan:
-Panjang sepal (SepalLengthCm)
-Lebar sepal (SepalWidthCm)
-Panjang daun bunga (PetalLengthCm)
-Lebar daun bunga (PetalWidthCm)
## 41

## Contoh Data Task Regresi
Contoh kasus:
Memprediksi harga rumah (kolom label: price)
berdasarkan:
## -luas (area)
-jumlah kamar tidur (bedrooms)
-jumlah kamar mandi (bathrooms)
-berapa kali rumah itu ditinggali sebelumnya (stories)
-apakah terletak di jalan raya atau tidak (mainroad)
-apakah memiliki ruang tamu atau tidak (guestroom)
-apakah memiliki basement atau tidak (basement)
-apakah memiliki pemanas air atau tidak (hotwaterheating)
-apakah memiliki AC atau tidak (airconditioning)
-apakah memiliki tempat parkir atau tidak (parking)
-apakah berada di daerah yang favorit atau tidak (prefarea)
-apakah memiliki perabot lengkap / ada beberapa perabot /
tidak ada perabot (furnishingstatus)
x = variabel independeny = variabel dependen / target / label
Pada task regresi, label merupakan variabel kontinu
## 42

## Contoh Data Task Clustering
Contoh kasus:
Mengelompokkan pelanggan ke dalam beberapa kelompok
berdasarkan:
-jenis kelamin (Gender)
-umur (Age)
-pendapatan tahunan (Annual Income ($))
-skor pengeluaran (Spending Score (1-100))
-pekerjaan (Profession)
-lama bekerja (Work Experience)
-Banyak anggota keluarga (Family Size)
x = variabel independen
Pada clustering, data tidak berlabel
## 43

## Statistik Deskriptif
●Alat yang sangat
penting dalam dunia
pengumpulan,
penyajian, dan
interpretasi data
●Digunakan untuk
mengenali pola, tren,
dan informasi yang
terkandung dalam
data.
## 44

## Statistik Deskriptif
Jenis dataUkuran PemusatanUkuran VariabilitasSebaran Data
NominalModus--Frekuensi nilai, Proporsi
OrdinalMedian, Modus--Frekuensi nilai, Proporsi
IntervalMean, Median, ModeVariance, Kuartil, Persentil, RangeFrekuensi interval nilai
RatioMean, Median, ModeVariance, Kuartil, Persentil, RangeFrekuensi interval nilai
## 45

## Analisis Data
Analisis yang dilakukan untuk memeriksa data dan
menentukan bagaimana data harus diproses sebelum
digunakan untuk pemodelan
Tujuan analisis data:
Memeriksa kesiapan data untuk digunakan pada
pemodelan, baik dari sisi kelengkapannya maupun
kualitasnya
## 46

## Pemeriksaan Kelengkapan Data
●Apakah semua data yang diperlukan sudah ada?
●Apakah semua variabel/kolom yang diperlukan sudah ada?
●Apakah data yang ada sudah mencakup periode waktu yang
diperlukan?
●Apakah jumlah instans sudah mencukupi
●Apakah sudah mencakup sebanyak mungkin kasus dunia nyata?
●Apakah jumlah data untuk setiap kelompok label sudah berimbang?
## 47

## Pemeriksaan Kualitas Data
●Apakah ada inkonsistensi data?
○Apakah ada klasifikasi atau pengkodean yang tidak dapat
dijelaskan?
○Apakah ada masalah dalam format seperti tanggal yang tidak
biasa, karakter ASCII?
●Apakah ada item yang tidak lengkap atau hilang (missing values)?
●Apakah ada duplikat data?
●Apakah ada nilai yang tidak biasa atau pencilan yang jelas?
●Seperti apa hubungan antar atribut data dan hubungan antara setiap
atribut dengan labelnya? (ada korelasi atau tidak)
## 48

Noisy Data and Inconsistent Data
●Tipe data kotor:
○Class (label) noise
■Sampel yang kontradiksi
■Sampel yang salah label
○Attribute noise
■Kesalahan entri data
■Pelanggaran terhadap konstrain
■Pengulangan white space (karakter yang
tidak terbaca atau tidak terlihat)
■Perbedaan unit pengukuran (contoh:
centimeter dengan meter)
■Perbedaan level agregasi (contoh:
akumulasi per hari dengan per minggu)
## 49

## Identifikasi Pencilan
## Aturan Umum:
Low outlier < Q1-1.5*IQR
High outlier > Q3+1.5*IQR
## IQR = Q3-Q1
## Q1: 19 ; Q3: 24
## IQR = Q3-Q1=24-19=5
Low outlier < 19 -(1,5 * 5)
High outlier > 24 + (1,5 * 5)
## 50

Identifikasi Pencilan menggunakan
## Visualisasi:
## Whisker Plot
## Median: 23; Q1: 19 ; Q3: 24
## IQR = Q3-Q1=24-19=5
## Min = 19-7.5=11.5
## Max = 24+7.5=31.5
Whisker Plot tanpaPencilan
Whisker Plot denganPencilan
## 51

Identifikasi Pencilan Menggunakan STD Fitur
## 52

Data yang Tidak Berimbang
## 53

## Eksplorasi Data Menggunakan Grafik
## Contoh Pie Chart:
Pengguna Mode Transportasi di DKI
## Jakarta
Tipe data: Nominal, Ordinal
## Contoh Histogram:
## Sebaran Nilai Matematika
## Siswa
Tipe data: Interval, Rasio
## Contoh Bar Chart:
Sebaran Pemilik Hewan di Kota
## Bogor
Tipe data: Nominal,
## Ordinal
## Diagram Univariat
## 54

## Eksplorasi Data Menggunakan Grafik
## Contoh Box Plot 1 Fitur:
Tipe data: Interval, Rasio
## Contoh Box Plot 3 Fitur:
Diagram Bi/Multivariat
## 55

## Contoh Scatter Plot:
Sebaran Tinggi Badan dan Berat Badan dari
Sampel Mahasiswa Univ. XYZ, 1 Agustus 2022
Tipe data: Interval, Rasio
Diagram Bi/Multivariat
## Contoh Heatmap
Sebaran Suhu Udara di Kota X 1949-1960
Tipe data: Interval, Rasio
## Eksplorasi Data Menggunakan Grafik
## 56

## Laporan Telaah Data
●Dibuat setelah selesai mendeskripsikan, menganalisis, dan
mengeksplorasi data
●Laporan berisi:
○Deskripsi data
○Deskripsi kualitas data
○Deskripsi kuantitas data
●Laporan telaah data akan digunakan pada tahap berikutnya, yaitu
persiapan data untuk pemodelan untuk menentukan langkah apa
saja yang perlu dilakukan di tahap persiapan data.
## 57

## 58

## Data Preparation
## Persiapan Data
●Proses dimana data yang sesuai dikumpulkan, dipilih,
dibersihkan, dan diorganisir sesuai dengan kebutuhan
bisnis untuk digunakan pada tahap pemodelan.
●Dilakukan setelah tahap pemahaman data.
○Laporan hasil pemahaman data digunakan sebagai
dasar untuk menentukan aksi apa yang harus
dilakukan pada tahap ini.
## 59

Select data or decide on the data to be used for analysis. One of the criteria
in selecting the data is that it  should be relevant  to the data science goal
that was identified in the business understanding phase. In selecting data,
you also need to list the data to be excluded and included and the reasons
for these decisions
## Select Data
Clean data by raising the data quality to the level required by the selected
analysis techniques. Here, you also need to describe what decisions and
actions were taken to address the data quality problems reported during the
Verify Data Quality task of the Data Understanding Phase
Clean data
Construct data by including derived attributes, entire new records, or
transformed values for existing attributes. This may be conducting encoding
methods especially for categorical variables or feature engineering
Construct data
Integrate data by combining from multiple tables or records to create
records or values. SQL knowledge and skill is very important and would
come in handy in this part
Integrate data
Format data by transforming the data but not necessarily change its
meaning but might be required by the modeling tool. An example would be
transforming your data to numerical matrix
Format data
## 60

## Data Preparation
## Tujuan Persiapan Data
●Meningkatkan kualitas data
●Memudahkan pemodelan
## 61

## Data Preparation
Berdasar Pengalaman dalam Persiapan Data
## 62
http ://www.khab aza.com/9laws
Kha baza, T. (20 14). From cognitive science to  da ta  minin g: the first in tell igence amplifier. In From A nimals to Robots an d B ack: Reflections o n
Hard Pro blems in the Stu dy of Co gnition: A  Colle ction in Honou r of Aaron  S loman(pp . 191-204 ). Cham: Sp ringer  Internationa l P ublishing .

## Data Preparation
Proses dalam Persiapan Data
1.Pemilihan Data
a.Record selection
b.Feature selection
2.Perbaikan Data
a.Mengisi missing values
b.Perbaikan error
c.Penanganan outlier
d.Penghapusan duplikasi
## 3. Konstruksi Data
a.Transformasi data
b.Encoding
c.Dimensionality reduction
## 4. Integrasi Data
a.Data Join
b.Append
## 63

## Data Preparation
Record Selection (Sampling)
●Sampling adalah proses dalam analisis statistik dimana peneliti mengambil
sejumlah pengamatan yang telah ditentukan sebelumnya dari populasi yang
lebih besar.
●Pengambilan sampel memungkinkan peneliti untuk melakukan studi tentang
kelompok besar dengan menggunakan sebagian kecil dari populasi.
## Sampel
## Sampel
## Populasi
## Teknik
## Sampling
## 64

## Data Preparation
## Kategori Metode Sampling
●Probability Sampling:
Teknik pengambilan sampel dimana sampel dari populasi yang lebih
besar dipilih dengan menggunakan metode berdasarkan teori
probabilitas.
●Non-Probability Sampling
Teknik pengambilan sampel dimana peneliti memilih sampel
berdasarkan penilaian subjektif, bukan pemilihan acak.
## 65

## Data Preparation
## Tahapan
## Melakukan
## Sampling
## 66

## Data Preparation
## Feature Selection
●Pemilihan fitur adalah proses pengurangan jumlah
variabel masukan saat mengembangkan model
machine learning.
## 67

## Data Preparation
## Tujuan Feature Selection
●Mengurangi jumlah variabel masukan untuk mengurangi biaya
komputasi pemodelan
●Dalam beberapa kasus, ditujukan untuk meningkatkan kinerja
model.
## 68

## Data Preparation
## Teknik Feature Selection
## 69

## Data Preparation
Teknik Feature Selection berbasis Unsupervised
●Tidak melibatkan variable
target
●Jika ada dua fitur yang
memiliki korelasi yang
kuat, hilangkan salah
satu fitur
## 70
http s://towardsdatascience.com/fe atu re-selecti on-with-pan das-e36 90ad8 504b

## Data Preparation
Teknik Feature Selection berbasis Filter
●Mengevaluasi hubungan antara setiap variabel masukan
dan variabel target (kelas) menggunakan:
## ○statistik
○memilih fitur yang penting (feature importance)
●Memilih variabel masukan yang memiliki hubungan paling
kuat dengan variabel target.
## 71

## Data Preparation
Proses dalam Persiapan Data (review)
1.Pemilihan Data
a.Record selection
b.Feature selection
2.Perbaikan Data
a.Mengisi missing values
b.Penghapusan duplikasi
c.Penanganan outlier
d.Perbaikan error
## 3. Konstruksi Data
a.Transformasi data
b.Encoding
c.Dimensionality reduction
## 4. Integrasi Data
a.Data Join
b.Append
## 72

## 73
A.Mengatasi Missing Values
1.Menghapus baris atau kolom dengan missing values
2.Mengisi dengan mean, median, atau modus
3.Mengisi dengan nilai tetap  yang ditentukan sendiri
4.Mengisi dengan interpolasi yang memperkirakan nilai yang hilang berdasarkan tren
data di sekitar
5.Menggunakan forward fill atau backward fill yaitu mengisi missing values dengan nilai
sebelumnya atau setelahnya dalam kolom yang sama
6.Mengisi missing values dengan prediksi (imputasi lanjutan), yaitu menggunakan
model untuk Prediksi nilai yang hilang berdasarkan nilai lain dalam dataset.
## 73

## 74
## B. Menghilangkan Duplikasi
•Dalam beberapa kasus, duplikasi data dapat mempengaruhi hasil
analisis, sehingga baris yang duplikat perlu dihapus.
•Mengapa duplikasi data perlu dihilangkan:
•Menghindari distorsi statistik (tidak akurat)
•Mengurangi overfitting dalam model
•Efisiensi pengolahan data
•Menghindari bias dalam hasil analisis
## 74

## 75
## C. Mengatasi Outliers
•Outliers biasanya dihapus dari data atau dilakukan imputasi seperti
halnya data yang hilang
## 75

## 76
## D. Memperbaiki Kesalahan Data
•Data yang salah dapat:
## •diperbaiki
## •dihapus
•dilakukan imputasi seperti halnya data yang hilang
## 76

## Data Preparation
Proses dalam Persiapan Data
1.Pemilihan Data
a.Record selection
b.Feature selection
2.Perbaikan Data
a.Mengisi missing values
b.Perbaikan error
c.Penanganan outlier
d.Penghapusan duplikasi
3.Konstruksi Data
a.Transformasi data
b.Encoding
c.Dimensionality reduction
## 4. Integrasi Data
a.Data Join
b.Append
## 77

## Data Preparation
## Transformasi Data
## 78

## Data Preparation
1.Data Smoothing (Binning)
Data binning adalah proses mengelompokkan nilai-nilai data kontinu
menjadi interval atau "bin" yang lebih besar, yang mewakili rentang
nilai tertentu.
●Pro:
•Dapat diterapkan pada data kategorik dan numerik.
•Model lebih robust dan mencegah overfitting.
●Kontra:
•Meningkatnya biaya kinerja perhitungan.
•Mengorbankan informasi.
•Untuk kolom data numerik, dapat menyebabkan redudansi untuk beberapa
algoritma.
•Untuk kolom data kategorik, label dengan frekuensi rendah berdampak negatif
pada robustness model statistik.
•Untuk ukuran data dengan 100 ribu baris, disarankan menggabungkan label/kolom
dengan record yang < 100 menjadi kategori baru, misal “Lain-lain”.
## 79
https://pandas.pydata.org/docs/reference/api/pandas.cut.html

## Data Preparation
## 2. Attribute Construction
●Atribut baru dibuat untuk membantu proses data mining dari
atribut yang sudah ada.
●Contoh: Membuat atribut baru 'area' dari atribut 'tinggi' dan 'lebar'.
## 80

## Data Preparation
## 3. Data Generalization
●Mengubah atribut data tingkat rendah menjadi atribut data tingkat tinggi
menggunakan hierarki konsep.
●Kegunaan:
○Mendapatkan gambaran data yang lebih jelas.
○Mengurangi kedetailan data
●Contoh:
○Data umur dapat berupa (10, 20, 30, 40) dalam sebuah dataset dapat
ditransformasikan ke tingkat konseptual yang lebih tinggi menjadi nilai kategori
anak-anak, remaja, dewasa, tua.
○Menggantikan alamat rumah individu dengan nama kota atau negara bagian.
## 81

## Data Preparation
## 4. Data Aggregation
●Metode menyimpan dan menyajikan data
dalam format ringkasan.
●Contoh:
Kumpulan data laporan penjualan suatu
perusahaan yang memiliki data penjualan
triwulanan setiap tahun dapat di-agregasi
untuk mendapatkan laporan penjualan
tahunan perusahaan.
## 82
https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html

## Data Preparation
## 5. Data Discretization
●Proses mengubah fungsi, model, dan
variabel kontinu menjadi diskrit.
●Contoh:
•misal berat badan <  65 kg (ringan); 65
– 80 kg (mid); > 80 kg (berat).
•pembulatan sebuah nilai riil ke nilai
terdekat
## 83

## Data Preparation
## 6. Data Normalization
●Definisi: Teknik penskalaan di mana nilai-nilai digeser
dan diubah skalanya sehingga nilainya berkisar antara
0 dan 1 ( rentang [0,1] ).
●Min-Max Normalization:
Misal Xmax dan Xmin masing-masing adalah nilai maksimum dan
minimum dari fitur.
-Ketika nilai X adalah nilai minimum dalam kolom, pembilangnya
adalah 0, dan karenanya X’ adalah 0.
-Sebaliknya, ketika nilai X adalah nilai maksimum dalam kolom,
pembilangnya sama dengan penyebutnya sehingga nilai X’ adalah 1.
-Jika nilai X berada di antara nilai minimum dan maksimum, maka
nilai X’ berada di antara 0 dan 1.
## 84

## Data Preparation
## Encoding
## 85
●Ada algoritma Machine Learning yang tidak dapat menerima input
berupa data kategorikal, harus berupa data numerik
●Contoh Teknik:
○ordinal encoding
○one-hot encoding

## Data Preparation
## Dimensionality
## Reduction
1.Mengurangi dimensi data namun tetap mempertahankan “semantik” data
2.Berbeda dengan “Feature Selection” dimana dimensi dikurangi dengan cara
menghapus atribut sehingga “semantik” data berubah
3.Contoh teknik:
○PCA (Principal Component Analysis)
○t-Distributed Stochastic Neighbor Embedding (t-SNE)
○Uniform Manifold Approximation and Projection (UMAP)
## 86
3 dimensi
2 dimensi
su mbe r  gamb ar: tow ardsd atasc ien ce.co m

## Data Preparation
Proses dalam Persiapan Data
1.Pemilihan Data
a.Record selection
b.Feature selection
2.Perbaikan Data
a.Mengisi missing values
b.Perbaikan error
c.Penanganan outlier
d.Penghapusan duplikasi
3.Konstruksi Data
a.Transformasi data
b.Encoding
c.Dimensionality reduction
## 4. Integrasi Data
a.Data Join
b.Append
## 87

•Concat
•Join
•Merge
## Integrasi Data
## 88

- Modeling : Mengembangkan Model (Pengetahuan)
## 89
## Membangun Skenario Pemodelan
Membuat strategi pencarian model terbaik
A.  Memilih Algoritma : Disesuaikan dengan Tugas Analytics  yang dipilih
1.k-Nearest Neighbor (k-NN)
2.Naïve Bayes
3.Regression Techniques
4.Support Vector Machines (SVMs)
5.Decision Trees
6.Random Forests
7.Deep Learning Algorithms
## 8.. . .
## Random
## Forest
## SVM
## Deep
## Learning

- Modeling : Mengembangkan Model (Pengetahuan)
## 90
## Membangun Skenario Pemodelan
Membuat strategi pencarian model terbaik
B. Membagi data: Sesuai dengan ketersediaan data
1.Data Latih: Untuk mengembangkan model
2.Data Uji: Untuk Mengukur performansi model
## Data
## Split
## Data
## Latih
## Data
## Uji
## Data
## Validasi

- Modeling : Mengembangkan Model (Pengetahuan)
## 91
## Membangun Skenario Pemodelan
Membuat strategi pencarian model terbaik
## C. Menentukan Langkah Eksperimen:
Untuk mendapatkan model  terbaik secara efisien dan efektif
Best GuessOne Factor at A Time
## Grid Search

- Modeling : Mengembangkan Model (Pengetahuan)
## 92
Membangun model
Mengembangkan model dengan Teknik ML
Pemilihan Algoritma Machine Learning (ML)
## Pembagian Data
## Penentuan Langkah Eksperimen
Tidak ada Algoritma yang SELALU TERBAIK untuk setiap dataset! Coba beberapa
algoritma!!

- Modeling : Mengembangkan Model (Pengetahuan)
## 93
Membangun model
Mengembangkan model dengan Teknik ML
A. Proses Pelatihan : Untuk mendapatkan model
## Data
## Latih
Teknik ML
## Model
1.k-Nearest Neighbor (k-NN)
2.Naïve Bayes
3.Regression Techniques
4.Support Vector Machines (SVMs)
5.Decision Trees
6.Random Forests
7.Deep Learning Algorithms
## 8.. . .

- Modeling : Mengembangkan Model (Pengetahuan)
## 94
Membangun model
Mengembangkan model dengan Teknik ML
## Model
B. Proses Pengujian : Untuk mengukur Performansi
## Data
## Uji
## Decision
## Metrik Performansi

## 5. Model Evaluation
## 95
## Mengevaluasi Performansi Model Yang Dihasilkan
## Mengevaluasi Model
Mengukur performansi model
Performansi Capaian vs Target
Memilih Model terbaik
## Mengevaluasi Proses
Menilai apakah proses sudah
maksimal
Review Proses untuk mencari
batasan atau kekurangan model

6.Deployment
## 96
„... the goal of the deployment phase is to run the model as part of the
built system on operational environment with certain performance
target”
Howdo weassurethatthemodelmeetthecriteria?

## Deployment
•Goals:
•To put the best model into AI application
•To operate the AI application in production environment
•Output:
•An operating AI application
## 97

## Deployment
## 98

## 99
## Thank You