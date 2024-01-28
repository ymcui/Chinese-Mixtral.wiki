## Chat with LM Studio

[LM Studio](https://lmstudio.ai) is a multi-platform (macOS, Windows, Linux) chat application for large language models, which supports GGUF models (llama.cpp compatible). The following briefly introduces basic usage. Please check their official website for more information.

### Step1: Download application

<img width="724" alt="image" src="https://github.com/ymcui/Chinese-Mixtral/assets/16095339/43be5862-c01e-42bc-bd05-5d29428add39">

### Step2: organize model folder

Create a new folder `models`, and organize the model file as follows (you can also use `ln` command here). For example, `hfl/chinese-mixtral-instruct` model can be organized as follows, where the GGUF model file should be placed.

```
- hfl
  - chinese-mixtral-instruct
    - ggml-model-q4_0.gguf
```

### Step3: configure model folder

Click the last button. In local models folder, click `change`, navigate the `models` folder which was created in the previous step. After this step, all supported models will be listed. Please select Mistral Instruct as the chat template.

<img width="1733" alt="image" src="https://github.com/ymcui/Chinese-Mixtral/assets/16095339/eb318cfd-dd08-4d34-8cf2-a1703e85db1b">

*Note: Currently, Mixtral model is recognized as LLaMA, which does not affect the model inference.*

### Step4: begin chat

Click the third button for chatting. You can choose the model on top of the interface. Right side bar shows system prompt, enabling GPU, context size, etc. Left side bar shows history conversations.

<img width="1733" alt="image" src="https://github.com/ymcui/Chinese-Mixtral/assets/16095339/bf78014f-1cdb-4363-b8bb-877f5c59eacb">
