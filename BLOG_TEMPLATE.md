# Building a Neural Machine Translation System: Urdu to Roman Urdu

## Introduction
In this project, I developed a Neural Machine Translation (NMT) system that translates Urdu text to Roman Urdu using a Bidirectional LSTM Encoder-Decoder architecture. This system addresses the challenge of making Urdu content accessible to users who are more comfortable with the Roman script.

## Technical Approach

### Architecture
- **Encoder**: Bidirectional LSTM with 2 layers, 512 hidden units
- **Decoder**: LSTM with 4 layers, 512 hidden units  
- **Embedding**: 256-dimensional word embeddings
- **Tokenization**: SentencePiece BPE with 8K vocabulary

### Dataset
- Source: Urdu Ghazals from Rekhta dataset
- Size: [X] sentence pairs after processing
- Preprocessing: Text normalization and pair alignment

### Training
- Optimizer: Adam with learning rate 0.001
- Batch size: 64
- Epochs: 20
- Teacher forcing ratio: 0.5
- Label smoothing: 0.1

## Experiments and Results

### Baseline Model
- Validation Perplexity: [X]
- Test BLEU Score: [X]
- Character Error Rate: [X]

### Hyperparameter Experiments
1. **Smaller Model** (emb=128, hidden=256)
   - Results: [X]

2. **Larger Hidden Size** (hidden=512)
   - Results: [X]

3. **Deeper Encoder** (3 layers)
   - Results: [X]

## Key Insights
- [Your observations about model performance]
- [Challenges faced and solutions]
- [Future improvements]

## Code and Demo
- GitHub: [Your repository link]
- Live Demo: [Streamlit app link]

## Conclusion
This project demonstrates the effectiveness of sequence-to-sequence models for low-resource language translation tasks. The system successfully translates Urdu poetry to Roman Urdu while maintaining semantic meaning.

---
*Built with PyTorch, SentencePiece, and Streamlit*
