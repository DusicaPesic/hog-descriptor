# Parallel Histogram of Oriented Gradients (HOG) – HPC

## 1. Opis problema

Histogram of Oriented Gradients (HOG) je algoritam iz oblasti računarskog vida koji se koristi za ekstrakciju karakteristika iz digitalnih slika. Algoritam se sastoji od više numerički zahtevnih faza, uključujući računanje gradijenata po pikselima, formiranje histograma orijentacija po ćelijama i normalizaciju blokova.

S obzirom na to da se većina operacija može izvršavati nezavisno nad različitim delovima slike, HOG algoritam je pogodan za paralelizaciju i predstavlja primer problema iz oblasti računarstva visokih performansi (HPC).

Cilj ovog projekta biće implementacija sekvencijalne i paralelizovane verzije HOG algoritma u programskim jezicima Python i Rust, kao i analiza skalabilnosti dobijenih rešenja.

---

## 2. Plan implementacije algoritma

Implementacija HOG algoritma biće podeljena u sledeće faze:

### Računanje gradijenata
Za svaki piksel biće izračunate horizontalna i vertikalna komponenta gradijenta, kao i intenzitet i orijentacija. Ova faza je potpuno lokalna i nezavisna po pikselima.

### Formiranje histograma po ćelijama
Slika će biti podeljena na ćelije fiksne veličine. Za svaku ćeliju biće formiran histogram orijentacija gradijenata sa unapred definisanim brojem binova.

### Normalizacija blokova
Više susednih ćelija biće grupisano u blokove, a njihovi histogrami normalizovani kako bi se smanjio uticaj promena osvetljenja i kontrasta.

### Generisanje izlaznih podataka
Kao rezultat algoritma biće generisan HOG deskriptor za svaku ulaznu sliku, a dobijeni rezultati biće zapisani u datoteku radi naknadne analize i vizualizacije.

## 3. Paralelizacija

### Python implementacija

U Python verziji paralelizacija je realizovana korišćenjem multiprocessing biblioteke. Slika je podeljena na nezavisne regione (po redovima), koji se obrađuju u zasebnim procesima.

Paralelizovani delovi algoritma obuhvataju:

  - računanje gradijenata po opsezima redova
  - izgradnju histograma po ćelijama
  - normalizaciju blokova po opsezima blok-redova
    
Nakon toga se parcijalni rezultati spajaju u finalni histogram i deskriptor. Agregacija je organizovana tako da je redosled deterministički (sortiranje po početnom indeksu opsega), dok je sama obrada dominantno paralelna.

### Rust implementacija

U Rust-u će paralelizacija biti realizovana korišćenjem niti. Svaka nit će obrađivati deo slike ili skup ćelija, dok će se rezultati prikupljati u zajedničke strukture podataka.

Posebna pažnja biće posvećena bezbednom deljenju podataka između niti i minimizaciji sinhronizacije u skladu sa Rust modelom vlasništva.

---

## 4. Plan eksperimenata skaliranja

Za analizu performansi biće sprovedeni eksperimenti jakog i slabog skaliranja.

Kod jakog skaliranja veličina problema će ostati konstantna, dok će se broj korišćenih procesorskih jezgara povećavati. Kod slabog skaliranja veličina problema će rasti proporcionalno broju jezgara, povećavanjem rezolucije slika ili broja ulaznih slika.

Vreme izvršavanja će se meriti za sekvencijalne i paralelizovane verzije, a dobijeni rezultati će se koristiti za izračunavanje ubrzanja i poređenje sa teorijskim modelima.

---

## 5. Vizualizacija i analiza rezultata

Rezultati eksperimenata biće analizirani i vizualizovani u Rust okruženju, pri čemu će fokus biti na merenju i poređenju performansi algoritma po iteracijama, gde iteracije predstavljaju obradu pojedinačnih ulaznih slika.

---

## 6. Plan proširenja projekta za diplomski rad

### 6.1. Cilj diplomskog rada

Cilj diplomskog rada je implementacija i komparativna analiza različitih strategija paralelizacije algoritma Histogram of Oriented Gradients (HOG) u višejezgarnim računarskim sistemima, korišćenjem programskog jezika Rust.

Proširenje projekta zasnivaće se na postojećoj Rust implementaciji HOG algoritma, sa fokusom na istraživanje uticaja različitih načina podele podataka i raspodele računarskih resursa na performanse i skalabilnost algoritma.

### 6.2. Strategije paralelizacije

Pored sekvencijalne implementacije, koja će služiti kao referentna verzija, biće implementirane i analizirane sledeće strategije paralelizacije:

- **Paralelizacija po redovima (Row-based parallelization)** – podela slike na horizontalne regione, pri čemu svaka nit obrađuje određeni opseg redova.

- **Paralelizacija po dvodimenzionalnim regionima (Tile-based parallelization)** – podela slike na manje pravougaone regione, uz analizu uticaja njihove veličine na performanse algoritma.

- **Paralelizacija po slikama (Image-level parallelization)** – istovremena obrada više nezavisnih ulaznih slika, pri čemu svaka nit izvršava kompletan HOG algoritam nad dodeljenom slikom.

- **Hibridna paralelizacija (Hybrid parallelization)** – kombinovanje paralelizacije unutar pojedinačne slike sa istovremenom obradom više slika, uz kontrolisanu raspodelu dostupnih računarskih resursa.


### 6.3. Plan eksperimenata

Istraživanje će obuhvatiti analizu uticaja sledećih parametara na performanse implementiranih rešenja:

- rezolucije ulaznih slika;
- broja ulaznih slika;
- broja korišćenih niti;
- granularnosti paralelizacije (veličine regiona);
- raspodele niti kod hibridne paralelizacije;
- različitosti rezolucija slika unutar ulaznog skupa podataka.

Eksperimentalna evaluacija biće sprovedena kroz eksperimente jakog i slabog skaliranja za sve implementirane strategije paralelizacije.


### 6.4. Metrike za evaluaciju performansi

Za komparativnu analizu implementiranih rešenja biće korišćene sledeće metrike:

- ukupno vreme izvršavanja (Execution Time);
- ubrzanje (Speedup);
- paralelna efikasnost (Parallel Efficiency);
- propusnost sistema (Throughput);
- vreme obrade pojedinačne slike (Latency).

Radi obezbeđivanja objektivnog poređenja, sve implementacije koristiće iste parametre HOG algoritma, iste ulazne podatke i iste eksperimentalne uslove, uz proveru numeričke ekvivalentnosti generisanih deskriptora.

### 6.5. Vizualizacija i analiza rezultata

Rezultati eksperimenata biće analizirani i vizualizovani u Rust okruženju.

Vizualizacija će obuhvatiti poređenje vremena izvršavanja, ubrzanja, paralelne efikasnosti i ostalih definisanih metrika za različite strategije paralelizacije, u zavisnosti od karakteristika ulaznih podataka i broja korišćenih niti.

Posebna pažnja biće posvećena analizi odnosa između vremena obrade pojedinačne slike i ukupne propusnosti sistema.

### 6.6. Očekivani rezultati i doprinos diplomskog rada

Na osnovu dobijenih eksperimentalnih rezultata biće:

- identifikovane prednosti i ograničenja pojedinačnih strategija paralelizacije;
- analiziran uticaj karakteristika ulaznih podataka na performanse algoritma;
- utvrđen uticaj granularnosti paralelizacije na performanse i skalabilnost algoritma;
- izvršeno poređenje paralelizacije unutar pojedinačne slike, paralelizacije između slika i njihove hibridne kombinacije;
- formirane preporuke za izbor odgovarajuće strategije paralelizacije u zavisnosti od karakteristika ulaznih podataka i dostupnih računarskih resursa.

Krajnji cilj istraživanja jeste utvrđivanje uslova pod kojima pojedinačne strategije paralelizacije ostvaruju najbolje performanse, kao i formiranje smernica za efikasno paralelno izvršavanje HOG algoritma u višejezgarnim računarskim sistemima.

