from langchain_core.prompts import PromptTemplate

from config import llm

prompt = PromptTemplate(
    input_variables=["description"],
    template="""
Convert the following description into a vivid, detailed prompt
suitable for AI image generation.

Description:
{description}

Image Prompt:
"""
)

chain = prompt | llm


def refine_prompt(description):

    response = chain.invoke(
        {
            "description": description
        }
    )

    return response.content