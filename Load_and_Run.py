import pandas as pd
from gensim import corpora, models, similarities
import dill, os
from datetime import datetime
import _pickle as cpickle
import jieba
import gzip
import gc
import json
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import sys
import joblib
from nltk.corpus import stopwords
import nltk

# from : https://stackoverflow.com/questions/41348621/ssl-error-downloading-nltk-data
# import ssl
#
# try:
#     _create_unverified_https_context = ssl._create_unverified_context
# except AttributeError:
#     pass
# else:
#     ssl._create_default_https_context = _create_unverified_https_context
# nltk.download()


top_patents = pd.DataFrame()
fileDirectory = os.getcwd() + '/All_Claims_Rolled_up/'
cut_keyword = []


def load_input_file(input_string):
    global cut_keyword
    global fileDirectory
    global top_patents
   # cut_keyword = jieba.lcut(input_string)
    tokenized = nltk.word_tokenize(input_string.lower())
    keyword = [word for word, pos in nltk.pos_tag(tokenized) if pos in 'NNP' or pos in 'JJ']
    cut_keyword = remove_stopwords(keyword)
    cut_keyword = list(dict.fromkeys(cut_keyword))
    print('a')



def match_input_claims():
    global cut_keyword
    global fileDirectory
    global top_patents
    for file in os.listdir(fileDirectory):
        print(file)
        with gzip.open(fileDirectory + file, "rb") as f:
            patent_data = joblib.load(f)
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print("Hello 1", current_time)
        patentnumber_claims_sim = pd.DataFrame()
        patentnumber_claims_sim['patent_number'] = patent_data['patent_id'].iloc[1:]
        patentnumber_claims_sim['new_claims'] = patent_data['new_claims'].iloc[1:]
        del patent_data
        with open(os.getcwd() + '/Dictionary/' + file, "rb") as f:
            dictionary = joblib.load(f)
        with gzip.open(os.getcwd() + '/tf-idf/' + file, "rb") as f:
            tfidf = joblib.load(f)
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print("Hello 5", current_time)
        with gzip.open(os.getcwd() + '/Index/' + file, "rb") as f:
            index = joblib.load(f)
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print("Hello 6", current_time)
        kw_vector = dictionary.doc2bow(cut_keyword)
        sim = index[tfidf[kw_vector]]
        patentnumber_claims_sim['sim'] = sim
        patentnumber_claims_sim = patentnumber_claims_sim.sort_values(by=['sim'], ascending=False)
        top_patents = top_patents.append(patentnumber_claims_sim[:10])
        del patentnumber_claims_sim
        now = datetime.now()
        current_time = now.strftime("%H:%M:%S")
        print("Hello 7", current_time)
    gc.enable()
    top_patents = top_patents.sort_values(by=['sim'], ascending=False)
    print(top_patents)


def remove_stopwords(cut_keyword):
    stop_words = set(stopwords.words('english'))
    filtered_sentence = []
    for w in cut_keyword:
        if w not in stop_words:
            filtered_sentence.append(w)
    cut_keyword=filtered_sentence
    return cut_keyword


def retrieve_top_patents():
    global cut_keyword
    global fileDirectory
    global top_patents
    return top_patents


def retrieve_top__patents_json():
    global cut_keyword
    global fileDirectory
    global top_patents
    top_patents_json = top_patents.to_json(orient='records')
    return top_patents_json


def top_topics():
    global cut_keyword
    global fileDirectory
    global top_patents
    vectorizer = TfidfVectorizer(stop_words='english',
                                 max_features=1000,  # keep top 1000 terms
                                 max_df=0.5,
                                 smooth_idf=True)
    X = vectorizer.fit_transform(top_patents['new_claims'])
    # SVD represent documents and terms in vectors
    svd_model = TruncatedSVD(n_components=20, algorithm='randomized', n_iter=100, random_state=122)
    svd_model.fit(X)
    terms = vectorizer.get_feature_names()
    wordcloud_string = ''
    for i, comp in enumerate(svd_model.components_):
        terms_comp = zip(terms, comp)
        sorted_terms = sorted(terms_comp, key=lambda x: x[1], reverse=True)[:7]
        print("Topic " + str(i) + ": ")
        for t in sorted_terms:
            wordcloud_string += t[0] + ' '
            print(t[0])
            print(" ")


def generate_wordcloud():
    global cut_keyword
    global fileDirectory
    global top_patents
    vectorizer = TfidfVectorizer(stop_words='english',
                                 max_features=1000,  # keep top 1000 terms
                                 max_df=0.5,
                                 smooth_idf=True)
    X = vectorizer.fit_transform(top_patents['new_claims'])
    # SVD represent documents and terms in vectors
    svd_model = TruncatedSVD(n_components=20, algorithm='randomized', n_iter=100, random_state=122)
    svd_model.fit(X)
    terms = vectorizer.get_feature_names()
    wordcloud_string = ''
    for i, comp in enumerate(svd_model.components_):
        terms_comp = zip(terms, comp)
        sorted_terms = sorted(terms_comp, key=lambda x: x[1], reverse=True)[:7]
        print("Topic " + str(i) + ": ")
        for t in sorted_terms:
            wordcloud_string += t[0] + ' '
    # Create and generate a word cloud image:
    wordcloud = WordCloud(max_font_size=50, max_words=100, background_color="white").generate(wordcloud_string)
    # Display the generated image:
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.show()


def load_patent_details():
    global cut_keyword
    global fileDirectory
    global top_patents
    with gzip.open(os.getcwd() + '/Patent/Patent_compressed.tsv', "rb") as f:
        patent_data_info = joblib.load(f)
    top_patents = top_patents.merge(patent_data_info, how="inner", left_on=top_patents['patent_number'].astype(str),
                                    right_on=patent_data_info['number'].astype(str))


def main(argv):
    now = datetime.now()
    current_time = now.strftime("%H:%M:%S")
    print("Enter", current_time)
    # input_string = ''.join(argv)
    input_string = 'A body of the watch including a top cover, a main circuit, a battery, and a bottom cover; A smart watch having The main circuit is a telephone function module, microphone module, recording module, speaker module, CPU module, control circuit module, GPS module, storage module, short-range wireless communication module, accelerometer sensor module, motor module, headphone jack module, connector Module, and temperature sensor module, The smartwatch is connected to one or more mobile phones, The phone number of the smart watch phone function module and the phone number of the mobile phone generate a correspondence comparison table, The correspondence comparison table is stored in the smart watch and the mobile phone, or stored in a telecommunications company server, or stored in a smart watch company server, The smart watch, the mobile phone, and the server detect connection security based on the correspondence comparison table; The wristwatch body also includes one or more dial-up buttons, each of the dial-up buttons configured to dial one corresponding phone number; When the short-range wireless communication module is in the off state, or when the value of the short-range wireless communication signal is less than a set value, the smartwatch sounds an alarm, When the smartwatch'
    load_input_file(input_string)
    match_input_claims()
    load_patent_details()
    retrieve_top_patents()
    top_topics()
    now = datetime.now()
    current_time = now.strftime("%H:%M:%S")
    print("Exit", current_time)


# Please provide the command line argy
if __name__ == "__main__":
    main(sys.argv[1:])