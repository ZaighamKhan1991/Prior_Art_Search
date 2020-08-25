import pandas as pd
import os
from datetime import datetime
import _pickle as cpickle
import gzip
import gc
import json

from gensim.parsing.preprocessing import STOPWORDS
from nltk.corpus import stopwords
import nltk
import multiprocessing
from gensim.summarization import summarize, keywords
from multiprocessing import Queue
import gensim

def remove_stop_words_nltk(cut_keyword):
    stop_words = set(stopwords.words('english'))
    filtered_sentence = []
    for w in cut_keyword:
        if w not in stop_words:
            filtered_sentence.append(w)
    cut_keyword = filtered_sentence
    return cut_keyword

def remove_stop_words_gensim(cut_keyword):
    all_stopwords_gensim = STOPWORDS

    stop_words = set(stopwords.words('english'))
    filtered_sentence = []
    tokens_without_sw = [word for word in cut_keyword if not word in all_stopwords_gensim]
    return tokens_without_sw

def remove_anagram(cut_keyword):
    filtered_sentence = []
    for w in cut_keyword:
        if len(w) >=3:
            filtered_sentence.append(w)
    cut_keyword=filtered_sentence
    return cut_keyword


def run_all_in_one(input_string, file, sema, queue):
    tokenized = nltk.word_tokenize(input_string.lower())
    keyword = [word for word, pos in nltk.pos_tag(tokenized) if pos in 'NNP' or pos in 'JJ']
    cut_keyword = remove_stop_words_gensim(keyword)
    cut_keyword = list(dict.fromkeys(cut_keyword))

    script_directory = os.getcwd() + '/scripts'
    file_directory = script_directory + '/new_claims/'
    now = datetime.now()
    current_time = now.strftime("%H:%M:%S")
    print("Start: Parsing directory at : ", current_time)

    print(file)
    with gzip.open(file_directory + file, "rb") as f:
        patent_data = cpickle.load(f)
    f.close()

    patent_number_claims_sim = pd.DataFrame()
    patent_number_claims_sim['patent_number'] = patent_data['patent_id'].iloc[1:]
    patent_number_claims_sim['new_claims'] = patent_data['new_claims'].iloc[1:]
    del patent_data

    with gzip.open(script_directory + '/dictionary/' + file, "rb") as f:
        dictionary = cpickle.load(f)
    f.close()
    with gzip.open(script_directory + '/tf-idf/' + file, "rb") as f:
        tf_idf = cpickle.load(f)
    f.close()
    with gzip.open(script_directory + '/index/' + file, "rb") as f:
        index = cpickle.load(f)
    f.close()

    kw_vector = dictionary.doc2bow(cut_keyword)
    sim = index[tf_idf[kw_vector]]

    patent_number_claims_sim['sim'] = sim
    patent_number_claims_sim = patent_number_claims_sim.sort_values(by=['sim'], ascending=False)

    top_patents = patent_number_claims_sim[:2]
    del patent_number_claims_sim
    gc.collect()

    now = datetime.now()
    current_time = now.strftime("%H:%M:%S")
    print("End: Parsing directory at : ", current_time)

    top_patents = top_patents.sort_values(by=['sim'], ascending=False)
    print(top_patents.head())

    queue.put(top_patents)
    sema.release()


def multi_proc_script(input_string, output_filename):
    concurrency = 2
    sema = multiprocessing.Semaphore(concurrency)
    all_processes = []
    script_directory = os.getcwd() + '/scripts'
    file_directory = script_directory + '/new_claims'

    q = Queue()
    rets = pd.DataFrame()

    for file in os.listdir(file_directory):
        sema.acquire()
        p = multiprocessing.Process(target=run_all_in_one, args=(input_string, file, sema, q))
        all_processes.append(p)
        p.start()

    for p in all_processes:
        ret = q.get()  # will block
        rets = rets.append(ret)

    for p in all_processes:
        p.join()

    print("Getting patent data")
    with gzip.open(script_directory + '/patent/patent_compressed.tsv', "rb") as f:
        patent_data_info = cpickle.load(f)

    print("Merging patent data")

    rets = rets.sort_values(by=['sim'], ascending=False)

    top_patents = rets.merge(patent_data_info, how="inner", left_on=rets['patent_number'].astype(str),
                             right_on=patent_data_info['number'].astype(str))
    top_patents = top_patents.drop(columns='key_0')
    print("Writing patent data")

    top_patents_json = top_patents.to_json(orient='records')
    file_name = output_filename + '.json'
    print("Writing to file")
    with open(script_directory + '/output/' + file_name, 'w') as f:
        f.write(top_patents_json + '\n')

    print("Getting CPC data")
    with gzip.open(script_directory + '/CPC/cpc_compressed.tsv', "rb") as f:
        cpc = cpickle.load(f)
    top_patents = top_patents.merge(cpc, how="inner", left_on=top_patents['patent_number'].astype(str),
                                    right_on=cpc['patent_id'].astype(str))
    top_patents = top_patents.drop(columns='key_0')

    temp = pd.DataFrame(top_patents.all_subgroup_id.str.split(',').tolist(), index=top_patents.patent_number).stack()
    temp = temp.reset_index()[[0, 'patent_number']]
    temp.columns = ['all_subgroup_id', 'patent_number']
    temp['group_id'] = temp['all_subgroup_id'].str[:4]
    cpc_group_count=temp.groupby('group_id', as_index=False)['patent_number'].count().sort_values(by='patent_number', ascending=False)
    file_name=output_filename + 'group_count.json'
    print("Writing group count to file")
    cpc_group = pd.read_csv(script_directory+'/CPC_Category/cpc_definition.txt', sep='->')
    cpc_group_count = cpc_group_count.merge(cpc_group, how="left", left_on=cpc_group_count['group_id'].astype(str),
                                            right_on=cpc_group['Group'].astype(str))
    cpc_group_count_json = cpc_group_count.to_json(orient='records')
    with open(script_directory+ '/output/' + file_name, 'w') as f:
        f.write(cpc_group_count_json + '\n')

    print("Getting Keywords")
    keywords_patents = '. '.join(top_patents['abstract'])
    tokenized = nltk.word_tokenize(keywords_patents)
    keyword = [word for word, pos in nltk.pos_tag(tokenized) if pos in 'NNP' or pos in 'JJ']
    keyword = remove_stop_words_gensim(keyword)
    keyword = remove_anagram(keyword)
    keyword = list(dict.fromkeys(keyword))
    file_name=output_filename + 'keywords_patents.json'
    print("Writing keywords to file")
    with open(script_directory+ '/output/' + file_name, 'w') as f:
        json.dump(keyword,f)
