import sys
import pandas as pd
from gensim import corpora, models, similarities
import dill
import os
from datetime import datetime
import _pickle as cpickle
import jieba
import gzip
import gc
import json
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from threading import Thread

class load_and_run(Thread):
    cut_keyword=[]
    fileDirectory=''
    top_patents=pd.DataFrame()

    def run(self):
        print("In Run")
        try:
            if self._target:
                self._target(self, *self._args, **self._kwargs)
        finally:
            del self._target, self._args, self._kwargs
            print('{} has finished!')

    def run_all_in_one(self, input_string, generated_time_stamp):
        print("Here in input files")
        print(input_string)
        self.cut_keyword = jieba.lcut(input_string)
        self.fileDirectory = os.getcwd() + '\\All_Claims_Rolled_up\\'

        for file in os.listdir(self.fileDirectory):
            print(file)

            with gzip.open(self.fileDirectory + file, "rb") as f:
                patent_data = cpickle.load(f)
            now = datetime.now()
            current_time = now.strftime("%H:%M:%S")
            print("Hello 1", current_time)
            patentnumber_claims_sim = pd.DataFrame()
            patentnumber_claims_sim['patent_number'] = patent_data['patent_id'].iloc[1:]
            patentnumber_claims_sim['new_claims'] = patent_data['new_claims'].iloc[1:]
            del patent_data
            with open(os.getcwd() + '\\Dictionary\\' + file, "rb") as f:
                dictionary = cpickle.load(f)
            with gzip.open(os.getcwd() + '\\tf-idf\\' + file, "rb") as f:
                tfidf = cpickle.load(f)
            now = datetime.now()
            current_time = now.strftime("%H:%M:%S")
            print("Hello 5", current_time)
            with gzip.open(os.getcwd() + '\\Index\\' + file, "rb") as f:
                index = cpickle.load(f)
            now = datetime.now()
            current_time = now.strftime("%H:%M:%S")
            print("Hello 6", current_time)
            kw_vector = dictionary.doc2bow(self.cut_keyword)
            sim = index[tfidf[kw_vector]]
            patentnumber_claims_sim['sim'] = pd.DataFrame(sim)
            patentnumber_claims_sim = patentnumber_claims_sim.sort_values(by=['sim'], ascending=False)
            self.top_patents = self.top_patents.append(patentnumber_claims_sim[:100])
            del patentnumber_claims_sim
            now = datetime.now()
            current_time = now.strftime("%H:%M:%S")
            print("Hello 7", current_time)
        gc.enable()
        self.top_patents = self.top_patents.sort_values(by=['sim'], ascending=False)
        with gzip.open(os.getcwd() + '\\Patent\\Patent_compressed.tsv', "rb") as f:
            patent_data_info = cpickle.load(f)
        self.top_patents = self.top_patents.merge(patent_data_info, how="inner", left_on=self.top_patents['patent_number'].astype(str),
                                        right_on=patent_data_info['number'].astype(str))
        top_patents_json = self.top_patents.to_json(orient='records')
        file_name=generated_time_stamp+'.txt'
        print("Writing to file")
        with open(file_name, 'w') as outfile:
            json.dump(os.getcwd() + '\\Output\\' + top_patents_json, outfile)