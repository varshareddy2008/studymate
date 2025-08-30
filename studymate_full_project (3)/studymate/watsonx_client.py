import os
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

class WatsonxLLM:
    def __init__(self, model_id="mistralai/mixtral-8x7b-instruct-v01"):
        api_key = os.getenv("WATSONX_APIKEY")
        url = os.getenv("WATSONX_URL")
        project_id = os.getenv("WATSONX_PROJECT_ID")
        space_id = os.getenv("WATSONX_SPACE_ID")

        creds = {"url": url, "apikey": api_key}
        self.model = ModelInference(model_id=model_id, credentials=creds, project_id=project_id, space_id=space_id)

    def ask(self, query, context):
        prompt = f"Answer the question using the context below.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
        params = {GenParams.MAX_NEW_TOKENS: 400, GenParams.TEMPERATURE: 0.3}
        response = self.model.generate(prompt=prompt, params=params)
        return response["results"][0]["generated_text"]
