"""Feed ordered token-ID fixtures through the native SGLang serving benchmark."""

import json


def main():
    from sglang.benchmark import serving
    from sglang.benchmark.datasets import DATASET_MAPPING, DatasetRow

    class TokenFixture:
        def __init__(self, args):
            self.args = args

        @classmethod
        def from_args(cls, args):
            return cls(args)

        def load(self, tokenizer, model_id=None):
            with open(self.args.dataset_path, encoding="utf-8") as fixture:
                rows = [json.loads(line) for line in fixture]
            if len(rows) != self.args.num_prompts:
                raise ValueError("Token fixture size differs from --num-prompts")
            valid_ids = set(tokenizer.get_vocab().values()) - set(
                tokenizer.all_special_ids
            )
            requests = []
            for row in rows:
                ids = row["input_ids"]
                if any(token not in valid_ids for token in ids):
                    raise ValueError(
                        "Token fixture contains IDs outside the pinned tokenizer vocabulary"
                    )
                requests.append(
                    DatasetRow(
                        prompt=ids, prompt_len=len(ids), output_len=row["output_len"]
                    )
                )
            return requests

    DATASET_MAPPING["custom"] = TokenFixture
    serving.cli_main()


if __name__ == "__main__":
    main()
