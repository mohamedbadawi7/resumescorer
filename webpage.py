from flask import Flask, render_template, request
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def scorer():
    if request.method == 'POST':

        resume = request.form['resume']
        jd = request.form['jd']
        
        resume = resume.lower()
        jd = jd.upper()

        stop_words = [
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
]

        def remove_stop_words_and_tokenize(text):
            words = text.split()
            filtered_words = [word for word in words if word not in stop_words]
            return filtered_words

        tokenized_res = remove_stop_words_and_tokenize(resume)
        tokenized_jd = remove_stop_words_and_tokenize(jd)


        from sklearn.feature_extraction.text import TfidfVectorizer

        # Sample job descriptions (can be just one for simple use)
        documents = [
            jd
        ]

        # Initialize vectorizer
        vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))

        # Fit and transform
        tfidf_matrix = vectorizer.fit_transform(documents)

        # Get feature names and scores for the first JD
        feature_names = vectorizer.get_feature_names_out()
        doc_index = 0  # index of the JD you're analyzing
        tfidf_scores = tfidf_matrix[doc_index].T.todense()

        # Pair terms with their scores
        keywords_with_scores = [
            (feature_names[i], tfidf_scores[i, 0])
            for i in range(len(feature_names))
            if tfidf_scores[i, 0] > 0
        ]

        # Sort by score descending
        keywords_with_scores = sorted(keywords_with_scores, key=lambda x: x[1], reverse=True)

        # Print top keywords
        max_score = 0
        res_score = 0
        missing_keywords = []
        for word, score in keywords_with_scores[:20]:
            max_score += score
            res_score += score if word in tokenized_res else 0 
            missing_keywords.append(word) if word not in tokenized_res else None
            # print(f"{word}: {score:.4f}")


        keyword_score = res_score / max_score if max_score > 0 else 0
        print(f"Keyword Score: {keyword_score:.4f}")
        if keyword_score > 0.45:
            print("Resume passes the keyword match threshold.")
            print(missing_keywords)


        import openai

        ai_prompt = f"""
        Compare the resume to the job description. Return only a JSON object with:

        {{
        "score": <integer from 0–100>,
        "suggestion in 10 words MAX": ""
        }}

        --- Job Description ---
        {jd}

        --- Resume ---
        {resume}
        """

        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert resume evaluator."},
                {"role": "user", "content": ai_prompt}
            ],
            temperature=0.3  # Keeps answers consistent
        )

        content = response['choices'][0]['message']['content']

        import json

        try:
            result = json.loads(content)
            return render_template('index.html', score=int(result['score']), suggestion=result['suggestion in 10 words MAX'])
        except:
            return "Failed to parse response:\n" + content
    
    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)