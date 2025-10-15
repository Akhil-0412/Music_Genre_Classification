# Project: Music Genre Classification with Deep Learning

This project explores and compares various deep learning architectures for classifying music into one of 10 genres using the GTZAN dataset. The project evaluates models on both image-based (Mel spectrograms) and audio-based features to identify the most effective architectures and techniques for this task.

---

### Tech Stack

* **Frameworks & Libraries:** PyTorch, Librosa, Scikit-learn, NumPy, Pandas
* [cite_start]**Models:** Custom CNNs, Fully Connected Networks, LSTMs with Attention, Conditional GANs (cGAN) [cite: 1195, 1217, 1238]
* [cite_start]**Techniques:** Mel Spectrograms, Data Augmentation, Batch Normalization, RMSprop Optimization, Early Stopping, GAN-based data synthesis [cite: 1162, 1206, 1213, 1233, 1238]
* [cite_start]**Dataset:** GTZAN Dataset (both `.wav` audio files and `.png` spectrogram images) [cite: 1161]

---

### Models & Experiments

A series of six distinct network architectures were systematically developed and evaluated. The experiments were split into two main approaches: classifying spectrogram images (NET1-NET4) and classifying raw audio features (NET5-NET6).

#### Part 1: Image-Based Classification (Spectrograms)

**NET 1: Baseline Fully Connected Network (FCN)**
* [cite_start]**Architecture**: A standard FCN with two hidden layers that takes a flattened 180x180x3 spectrogram image as input[cite: 1196, 1197].
* [cite_start]**Key Finding**: This model served as a baseline and highlighted the limitations of non-spatial architectures, as flattening the image discards crucial structural information[cite: 1198].
* **Best Accuracy**: 57.44%

**NET 2: Convolutional Neural Network (CNN)**
* [cite_start]**Architecture**: A custom CNN with two convolutional blocks, each followed by a max-pooling layer, designed to capture spatial hierarchies in the spectrograms[cite: 1201, 1202].
* [cite_start]**Key Finding**: The CNN significantly outperformed the FCN, demonstrating the clear advantage of convolutional layers for image-based tasks[cite: 1203].
* **Best Accuracy**: 62.38%

**NET 3: CNN with Batch Normalization (BN)**
* [cite_start]**Architecture**: Identical to NET 2, but with the addition of Batch Normalization layers after each convolution to stabilize training[cite: 1206, 1207].
* [cite_start]**Key Finding**: Adding Batch Normalization provided a dramatic performance boost, improving model stability and generalization[cite: 1209].
* **Best Accuracy**: 74.26%

**NET 4: CNN with BN and RMSprop Optimizer**
* [cite_start]**Architecture**: Identical to NET 3, but this experiment swapped the Adam optimizer for RMSprop to compare their effectiveness[cite: 1212, 1213].
* [cite_start]**Key Finding**: The RMSprop optimizer yielded the best overall performance among all image-based models, though it showed signs of more severe overfitting on longer training runs[cite: 1215, 1216].
* **Best Accuracy: 75.25%**

#### Part 2: Audio-Based Classification (Raw Features)

**NET 5: RNN with LSTM and Attention**
* [cite_start]**Architecture**: An audio-based model using a 2-layer bidirectional LSTM to process Mel spectrograms, enhanced with an attention mechanism to focus on the most informative time steps in the audio[cite: 1218, 1232, 1234].
* [cite_start]**Key Finding**: This model effectively learned temporal patterns from audio but showed signs of overfitting, with high training accuracy that didn't fully translate to the validation set[cite: 1235, 1251].
* [cite_start]**Best Accuracy**: 66.00% [cite: 899-924]

**NET 6: RNN with LSTM + GAN Augmentation**
* **Architecture**: This model extends NET 5 by first training a Conditional Generative Adversarial Network (cGAN) to generate synthetic Mel spectrograms. [cite_start]The original training data was then augmented with these synthetic samples[cite: 1238, 1241].
* **Key Finding**: The GAN-augmented data acted as a regularizer, improving the model's generalization. [cite_start]This resulted in the highest test accuracy among the audio-based models, even though its peak validation accuracy was slightly lower than NET 5's[cite: 1242, 1251].
* [cite_start]**Best Accuracy: 69.00%** [cite: 77]

### Project Conclusion

The experiments demonstrated that for image-based spectrogram classification, a **CNN with Batch Normalization (NET 4)** was the most effective architecture, achieving the highest overall accuracy of **75.25%**. For audio-based classification, augmenting the dataset with a **cGAN (NET 6)** improved model generalization and achieved the best result of **69.00%**.

---

### Dataset

This project uses the public **GTZAN Genre Collection** dataset. For the models to run, you must download the dataset and place it in a folder named `data/` inside this project directory.

[cite_start]*Note: The preprocessing script automatically detects and excludes the corrupted `jazz.00054.wav` file to ensure stable training.* [cite: 1183]

* **Dataset Source**: [http://mars.cs.uvic.ca/datasets/gtzan/](http://mars.cs.uvic.ca/datasets/gtzan/) (or available on Kaggle).

---

### How to Run

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/Akhil-0412/Projects.git](https://github.com/Akhil-0412/Projects.git)
    cd Projects/Project_Music_Genre_Classification
    ```
2.  **Set Up the Dataset:** Download the GTZAN dataset from the link above and place the `genres_original` folder inside a `data/` directory.

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
4.  **Run the Notebook:** Open and run the cells in the `src/main.ipynb` Jupyter Notebook.