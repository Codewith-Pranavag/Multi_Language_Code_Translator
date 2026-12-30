
import gradio as gr
from translator import translate_code


def convert_code(code, source_language, target_language):

    if not code or not code.strip():
        return ""

    if source_language == target_language:
        return "Please select two different programming languages."

    try:
        return translate_code(
            code,
            source_language,
            target_language
        )

    except Exception as e:
        return f"Translation Error: {str(e)}"


def clear_all():
    return "", "C++", "Python", ""


languages = ["C++", "Python", "Java"]

with gr.Blocks(title="Multi-Language Code Converter") as demo:

    gr.Markdown(
        """
        # Multi-Language Code Converter

        Convert code between C++, Python and Java using AI.

        **Powered by Qwen2.5-Coder-1.5B-Instruct**
        """
    )

    with gr.Row():

        source_language = gr.Dropdown(
            choices=languages,
            value="C++",
            label="Input Language"
        )

        target_language = gr.Dropdown(
            choices=languages,
            value="Python",
            label="Convert To"
        )

    with gr.Row():

        code_input = gr.Textbox(
            label="Enter Your Code",
            lines=20,
            placeholder="Paste your source code here..."
        )

        code_output = gr.Textbox(
            label="Converted Code",
            lines=20,
            interactive=False
        )

    with gr.Row():

        translate_btn = gr.Button(
            "Convert Code",
            variant="primary"
        )

        clear_btn = gr.Button("Clear")

    translate_btn.click(
        fn=convert_code,
        inputs=[
            code_input,
            source_language,
            target_language
        ],
        outputs=code_output
    )

    clear_btn.click(
        fn=clear_all,
        inputs=None,
        outputs=[
            code_input,
            source_language,
            target_language,
            code_output
        ]
    )

    gr.Markdown(
        """
        ---
        **Supported Languages:** C++, Python, Java

        **Model:** Qwen2.5-Coder-1.5B-Instruct

        **Execution:** Local CPU/GPU inference

        **Built with:** Python + Hugging Face + Gradio
        """
    )


if __name__ == "__main__":
    demo.launch()
