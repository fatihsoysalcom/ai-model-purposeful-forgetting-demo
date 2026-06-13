# AI Model Purposeful Forgetting Demo

This example demonstrates the concept of 'purposeful forgetting' in AI models. It first trains a simple classification model on a dataset that includes a specific 'sensitive' data point, showing the model learns this point even if it's an outlier. Then, it simulates forgetting by retraining a new model on the same dataset but *without* the sensitive data, illustrating how the model's prediction for the sensitive point changes, effectively removing its influence.

## Language

`python`

## How to Run

1. Ensure you have Python and scikit-learn installed (`pip install scikit-learn numpy`).
2. Save the code as `main.py`.
3. Run from your terminal: `python main.py`

## Original Article

This example accompanies the Turkish article: [Yapay Zeka Ajanları Neden Unutmayı Öğrenmeli? Amaçlı Unutma Sanatı](https://fatihsoysal.com/blog/yapay-zeka-ajanlari-neden-unutmayi-ogrenmeli-amacli-unutma-sanati/).

## License

MIT — see [LICENSE](LICENSE).
