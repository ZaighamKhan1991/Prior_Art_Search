import pandas as pd
from gensim import corpora, models, similarities
import jieba
import dill, os
from datetime import datetime
import _pickle as cpickle
import gzip

def roll_up_claims():
	#Roll up the patents to concat all claims of one patent number and keep only the first row
	#Add your path where the claims are kept
	fileDirectory=os.getcwd()+'\\Input\\'
	os.mkdir(os.getcwd()+'\\All_Claims_Rolled_up\\')
	for file in os.listdir(fileDirectory):
		print(file)
		patent_data = pd.read_csv(fileDirectory+'/'+file, delimiter='\t')
		patent_data['text']=patent_data['text'].apply(str)
		patent_data['new_claims'] = patent_data[['uuid','patent_id','text','dependent','exemplary']].groupby(['patent_id'], as_index=False)['text'].transform(lambda x:''.join(x))
		patent_data=patent_data.drop_duplicates(['patent_id'],keep='first')    
		#Add your path to save the rolled up claims
		with gzip.open(os.getcwd()+'\\All_Claims_Rolled_up\\'+file,"wb") as f:
			cpickle.dump(patent_data,f,protocol=-1)

def save_corpus():
	#file directory where the rolled up claims are kept
	fileDirectory=os.getcwd()+'\\All_Claims_Rolled_up\\'
	os.mkdir(os.getcwd()+'\\Dictionary\\')
	os.mkdir(os.getcwd()+'\\tf-idf\\')
	os.mkdir(os.getcwd()+'\\Index\\')
	
	for file in os.listdir(fileDirectory):
		print(file)
		with gzip.open(os.getcwd()+'\\All_Claims_Rolled_up\\'+file,"rb") as f:
			patent_data = cpickle.load(f)
		now = datetime.now()
		current_time = now.strftime("%H:%M:%S")
		print("Starting this file at",current_time)
		training_data=patent_data['new_claims'].iloc[1:]
		del patent_data
		texts = [[text for text in doc.split()] for doc in training_data]
		dictionary = corpora.Dictionary(texts)
		#Add Place where dictionary is to be saved
		with gzip.open(os.getcwd()+'\\Dictionary\\'+file,"wb") as f:
			cpickle.dump(dictionary,f,protocol=-1)
		f.close()
		corpus = [dictionary.doc2bow(text) for text in texts]
		tfidf = models.TfidfModel(corpus)
		#Add Place where tf-idf is to be saved
		with gzip.open(os.getcwd()+'\\tf-idf\\'+file,"wb") as f:
			cpickle.dump(tfidf,f,protocol=-1)
		f.close()
		index = similarities.SparseMatrixSimilarity(tfidf[corpus], num_features = feature_cnt)
		#Add place where index is to be saved
		with gzip.open(os.getcwd()+'\\Index\\'+file,"wb") as f:
			cpickle.dump(index,f,protocol=-1)
		f.close()
		now = datetime.now()
		current_time = now.strftime("%H:%M:%S")
		print("Current Time =", current_time)

def save_patent_info():
	#Place where Patent Data is saved
	patent_info = pd.read_csv(os.getcwd()+'\\Patent\\Patent.tsv', delimiter='\t')
	with gzip.open(os.getcwd()+'\\Patent\\Patent_compressed.tsv',"wb") as f:
		cpickle.dump(patent_info,f,protocol=-1)
	

def main():
	roll_up_claims()
	save_corpus()
	save_patent_info()
	
if __name__=="__main__":
    main()		

