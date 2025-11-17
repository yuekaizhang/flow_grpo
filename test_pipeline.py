import os
from tqdm.auto import tqdm
import torch
import torchaudio
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
import random
import json

from pipeline_zipvoice import ZipVoicePipeline


class SpeechPromptDataset(Dataset):
    def __init__(self, target_text_path, split='train', prompt_dataset_name="yuekai/aishell", prompt_dataset_split="test"):
        # Load target texts
        self.target_texts = []
        if target_text_path.endswith(".jsonl"):
            with open(target_text_path, 'r', encoding='utf-8') as f:
                for line in f:
                    self.target_texts.append(json.loads(line)['text'])
        elif target_text_path.endswith(".txt"):
            with open(target_text_path, 'r', encoding='utf-8') as f:
                self.target_texts = [line.strip() for line in f.readlines()]
        else:
            raise FileNotFoundError(f"Neither {target_text_path} found.")

        # Load prompt dataset
        self.prompt_dataset = load_dataset("yuekai/aishell", "test", trust_remote_code=True)["test"]

    def __len__(self):
        return len(self.target_texts)

    def _get_random_prompt(self):
        random_idx = random.randint(0, len(self.prompt_dataset) - 1)
        sample = self.prompt_dataset[random_idx]
        
        prompt_text = sample["text"].replace(" ", "")
        
        audio_data = sample["audio"]
        # The audio array is already a numpy array, convert it to a tensor.
        audio_array = torch.from_numpy(audio_data["array"]).float()
        sample_rate = audio_data["sampling_rate"]
        
        return prompt_text, audio_array, sample_rate

    def __getitem__(self, idx):
        target_text = self.target_texts[idx]
        prompt_text, prompt_wav, prompt_sampling_rate = self._get_random_prompt()
        
        item = {
            'id': f'item_{idx}',
            'prompt_wav': prompt_wav,
            'prompt_sampling_rate': prompt_sampling_rate,
            'prompt_text': prompt_text,
            'target_text': target_text
        }
        return item
    
    @staticmethod
    def collate_fn(batch):
        target_sampling_rate = 24000
        ids, prompt_wavs_list, prompt_texts_list, target_texts_list = [], [], [], []
        
        for item in batch:
            prompt_wav = item['prompt_wav']
            prompt_sampling_rate = item['prompt_sampling_rate']
            
            if prompt_sampling_rate != target_sampling_rate:
                resampler = torchaudio.transforms.Resample(
                    orig_freq=prompt_sampling_rate, new_freq=target_sampling_rate,
                )
                prompt_wav = resampler(prompt_wav)
            
            prompt_wavs_list.append(prompt_wav)
            prompt_texts_list.append(item['prompt_text'])
            target_texts_list.append(item['target_text'])
            ids.append(item['id'])
            
        return ids, prompt_wavs_list, prompt_texts_list, target_texts_list


def main():
    model_name = "zipvoice_distill"
    dataset_name = "aishell-3-cosy.jsonl"
    batch_size = 4
    res_dir = "results_new"
    
    os.makedirs(res_dir, exist_ok=True)

    pipeline = ZipVoicePipeline(model_name=model_name)
    dataset = SpeechPromptDataset(target_text_path=dataset_name, split='train')
    # For testing, let's just use a small subset
    dataset = torch.utils.data.Subset(dataset, range(batch_size * 2))

    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=SpeechPromptDataset.collate_fn)

    for batch in tqdm(data_loader):
        ids, prompt_wavs_list, prompt_texts_list, target_texts_list = batch

        output_wavs, log_prob, prev_sample_mean, std_dev_t = pipeline(
            prompt_text=prompt_texts_list,
            prompt_wav=prompt_wavs_list,
            text=target_texts_list,
            enable_sde=True,
            sde_noise_level=0.8,
        )

        for i, wav in enumerate(output_wavs):
            save_path = f"{res_dir}/{ids[i]}.wav"
            torchaudio.save(save_path, wav, sample_rate=pipeline.sampling_rate)
            print(f"Saved to {save_path}")

if __name__ == "__main__":
    main()
