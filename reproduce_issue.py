from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    'This is the first document.',
    'This is the second second document.',
    'And the third one.',
    'Is this the first document?',
]

vocabulary = ['and', 'document', 'first', 'is', 'one', 'second', 'the', 'third', 'this']

vectorizer = CountVectorizer(vocabulary=vocabulary)

print("Has vocabulary_ attribute before transform:", hasattr(vectorizer, "vocabulary_"))

try:
    feature_names = vectorizer.get_feature_names()
    print("Feature names before transform:", feature_names)
except Exception as e:
    print("Error in get_feature_names() before transform:", str(e))

vectorizer.transform(corpus)

print("Has vocabulary_ attribute after transform:", hasattr(vectorizer, "vocabulary_"))

try:
    feature_names = vectorizer.get_feature_names()
    print("Feature names after transform:", feature_names)
except Exception as e:
    print("Error in get_feature_names() after transform:", str(e))

print("Script completed successfully, no errors.")
