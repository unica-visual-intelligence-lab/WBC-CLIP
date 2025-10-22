White blood cell (WBC) analysis is vital for clinical diagnostics but remains challenging due to variability in sample preparation and staining, as well as the inherent morphological heterogeneity of the cells.
We present WBC-CLIP, a novel dual-encoder framework that enhances WBC classification and analysis by integrating image data with rich textual descriptions derived from quantitative morphological features.

Our approach leverages multiple large language models to convert numerical and categorical cell attributes into diverse, semantically enriched textual descriptions. These captions are then jointly embedded with their corresponding WBC images using a contrastive learning strategy inspired by the CLIP architecture, which facilitates robust cross-modal associations.
The proposed framework not only advances the state-of-the-art in automated WBC analysis but also offers improved explainability, addressing critical challenges in computer-aided diagnostics.

This work is based on this repository: https://github.com/moein-shariatnia/OpenAI-CLIP

This is the dataset used to train the models: https://github.com/apple2373/wbcatt

This is the dataset used to test them: https://github.com/intelligentMachines-ITU/Blood-Cancer-Dataset-Lukemia-Attri-MICCAI-2024

The LLM Description Creator is the code used to generate the captions (captions.csv) based on the attributes declared in the WBCAtt dataset.

It is sufficient to change the paths to the WBCAtt and LeukemiaAttri datasets' images to start training and testing the models. Some tests are already present.
