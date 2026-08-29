
#NEED TO ADD pip install scikit-learn


from sklearn.feature_extraction.text import TfidfVectorizer



from sklearn.metrics.pairwise import cosine_similarity

class AdvancedPlagiarismDetector:
    def __init__(self):
        # stop_word automatically filters out words like the ,is, and
        self.vectorizer = TfidfVectorizer(stop_words='english')

    def calculate_similarity(self, doc1, doc2):
        """Calculates the Cosine Similarity percentage."""
        try:
            # converts into a mathematicakl matrix
            tfidf_matrix = self.vectorizer.fit_transform([doc1, doc2])
            
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            return similarity[0][0] * 100
        except ValueError:
            return 0.0

    def get_overlapping_words(self, doc1, doc2):
        """Finds the meaningful words that appear in both documents."""
        try:
            tfidf_matrix = self.vectorizer.fit_transform([doc1, doc2])
            feature_names = self.vectorizer.get_feature_names_out()
            
            # get the mathematial scores for both document
            doc1_scores = tfidf_matrix.toarray()[0]
            doc2_scores = tfidf_matrix.toarray()[1]
            
            shared_words = []
            for i in range(len(feature_names)):
                if doc1_scores[i] > 0 and doc2_scores[i] > 0:
                    shared_words.append(feature_names[i])
                    
            return shared_words
        except ValueError:
            return []


if __name__ == "__main__":
    file1_path = r"C:\Users\SACHIN\Desktop\original.txt"
    file2_path = r"C:\Users\SACHIN\Desktop\suspect.txt"

    try:
        with open(file1_path, 'r', encoding='utf-8') as f1:
            doc1 = f1.read()
            
        with open(file2_path, 'r', encoding='utf-8') as f2:
            doc2 = f2.read()

        detector = AdvancedPlagiarismDetector()
        
        score = detector.calculate_similarity(doc1, doc2)
        shared_words = detector.get_overlapping_words(doc1, doc2)
        
        print("\n" + "="*50)
        print(" 🕵️‍♂️ PLAGIARISM DETECTION REPORT")
        print("="*50)
        print(f"Similarity Score: {score:.2f}%\n")
        
        if score > 0:
            print("Suspicious Overlapping Words (excluding common filler):")
            print(", ".join(shared_words))
        else:
            print("No significant overlap detected.")
        print("="*50 + "\n")
        
    except FileNotFoundError as e:
        print(f"\nError: Could not find the file.")
        print("Please make sure 'original.txt' and 'suspect.txt' are saved on your Desktop!")
