

import os
import pickle
from pathlib import Path
from collections import Counter
from time import perf_counter
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt

from utils.timeseries_dataset import TimeseriesDataset
from utils.config import *

import torch
from torch.utils.data import DataLoader

import numpy as np
import pandas as pd


class Evaluator:
	"""A class with evaluation tools
	"""

	def predict(
		self,
		model,
		fnames,
		data_path,
		batch_size=64,
		deep_model=True,
	):
		"""Predict function for all the models

		:param model: the object model whose predictions we want
		:param fnames: the names of the timeseries to be predicted
		:param data_path: the path to the timeseries
			(please check that path and fnames together make the complete path)
		:param batch_size: the batch size used to make the predictions
		:param deep_model:
		:return df: dataframe with timeseries and predictions per time series
		"""

		# Setup
		all_preds = []
		inf_time = []

		loop = tqdm(
			fnames,
			total=len(fnames),
			desc="Computing",
			unit="files",
			leave=True
		)

		# Main loop
		for fname in loop:
			# Fetch data for this specific timeserie
			data = TimeseriesDataset(
				data_path=data_path,
				fnames=[fname],
				verbose=False
			)

			if deep_model:
				tic = perf_counter()
				preds = self.predict_timeseries(model, data, batch_size=batch_size, device='cuda')
			else:
				X_val, y_val = data.__getallsamples__().astype('float32'), data.__getalllabels__()
				tic = perf_counter()
				preds = self.predict_timeseries_non_deep(model, X_val, y_val)

			# Compute metric value
			counter = Counter(preds)
			most_voted = counter.most_common(1)
			toc = perf_counter()

			# Save info
			all_preds.append(detector_names[most_voted[0][0]])
			inf_time.append(toc-tic)

		fnames = [x[:-4] for x in fnames]

		return pd.DataFrame(data=zip(all_preds, inf_time), columns=["class", "inf"], index=fnames)

	def predict_timeseries(self, model, val_data, batch_size, device='cpu', k=1):
		all_preds = []

		# Timeserie to batches
		val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

		for batch in val_loader:
			# Adjust the unpacking based on the number of items in the batch
			if len(batch) == 5:
				inputs, labels, soft_labels, texts, dataset_ids = batch
			elif len(batch) == 4:
				inputs, labels, soft_labels, texts = batch
				dataset_ids = None
			elif len(batch) == 3:
				inputs, labels, soft_labels = batch
				texts = None
				dataset_ids = None
			elif len(batch) == 2:
				inputs, labels = batch
				soft_labels = None
				texts = None
				dataset_ids = None
			else:
				inputs = batch[0]  # Assuming the batch only has inputs if there's one item
				labels = None
				soft_labels = None
				texts = None
				dataset_ids = None

			# Move data to the same device as model
			inputs = inputs.to(device)
			if labels is not None:
				labels = labels.to(device)
			if dataset_ids is not None:
				dataset_ids = dataset_ids.to(device)

			# 处理文本特征
			from text_process import process_text
			from utils.train_deep_model_utils import TextMLP
			from transformers import BertModel
			import os
			script_dir = os.path.dirname(os.path.abspath(__file__))
			local_bert_path = os.path.join(script_dir, '..', 'models', 'blocks', 'bert-base-uncased')
			try:
				bert_model = BertModel.from_pretrained(local_bert_path).to(device).eval()
				mlp_text = TextMLP(768, 64).to(device)
				text_features = process_text(texts, device, output_dim=64, bert_model=bert_model, mlp_text=mlp_text, LLM_mode='eval')
			except Exception as e:
				print(f"无法加载BERT模型: {e}")
				text_features = None

			# Make predictions
			outputs = model(inputs.float(), dataset_ids, text_features)

			# Compute topk acc
			preds = outputs.argmax(dim=1)
			all_preds.extend(preds.tolist())

		return all_preds

	def predict_timeseries_non_deep(self, model, X_val, y_val):
		all_preds = []
		all_acc = []

		# Make predictions
		preds = model.predict(X_val)

		# preds = outputs.argmax(dim=1)
		# acc = (y_val == preds).sum() / y_val.shape[0]

		# all_acc.append(acc)
		all_preds.extend(preds.tolist())

		return all_preds


def save_classifier(model, path, fname=None):
	# Set up
	timestamp = datetime.now().strftime('%d%m%Y_%H%M%S')
	fname = f"model_{timestamp}" if fname is None else fname

	# Create saving dir if we need to
	filename = Path(os.path.join(path, f"{fname}.pkl"))
	filename.parent.mkdir(parents=True, exist_ok=True)

	# Save
	with open(filename, 'wb') as output:
		pickle.dump(model, output, pickle.HIGHEST_PROTOCOL)

	return str(filename)


def load_classifier(path):
	"""Loads a classifier/model that is a pickle (.pkl) object.
	If the path is only the path to the directory of a given class
	of models, then the youngest model of that class is retrieved.

	:param path: path to the specific classifier to load,
		or path to a class of classifiers (e.g. rocket)
	:return output: the loaded classifier
	"""

	# If model is not given, load the latest
	if os.path.isdir(path):
		models = [x for x in os.listdir(path) if '.pkl' in x]
		models.sort(key=lambda date: datetime.strptime(date, 'model_%d%m%Y_%H%M%S.pkl'))
		path = os.path.join(path, models[-1])
	elif '.pkl' not in path:
		raise ValueError(f"Can't load this type of file {path}. Only '.pkl' files please")

	filename = Path(path)
	with open(f'{filename}', 'rb') as input:
		output = pickle.load(input)

	return output

'''
	def predict_non_deep(self, model, X_val, y_val):
		all_preds = []
		all_acc = []

		# Make predictions
		preds = model.predict(X_val)

		# preds = outputs.argmax(dim=1)
		# acc = (y_val == preds).sum() / y_val.shape[0]

		# all_acc.append(acc)
		all_preds.extend(preds.tolist())

		return all_preds
'''