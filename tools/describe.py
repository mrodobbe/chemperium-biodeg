"""Maintainer tool: generate text descriptions of molecules with an LLM.

Writes one description per molecule to a CSV column. The descriptions are the text that is
encoded and distilled into the graph models (``chemperium-distill``, ``--description_column``).
Scoring with chemperium-biodeg never calls an LLM; this script is not part of the installed package.

    python tools/describe.py molecules.csv -o descriptions.csv --model MODEL [--property NAME]

Needs pandas, rdkit and the client library of the provider, which is detected from the model name:
- Google Gemini (model names starting with "gemini"): ``pip install google-genai``, ``GEMINI_API_KEY``
- Anthropic Claude (model names starting with "claude"): ``pip install anthropic``, ``ANTHROPIC_API_KEY``
- OpenAI GPT (model names starting with "gpt" or "o"): ``pip install openai``, ``OPENAI_API_KEY``

The run can be interrupted and resumed: molecules already described in the output CSV are skipped.
"""

import logging
import time
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a computational chemist. Given a molecule and a target molecular property, "
    "provide a concise scientific description of the molecule's structural and electronic "
    "features that are most relevant to predicting that property. Focus on:\n"
    "- Functional groups and their known influence on the property\n"
    "- Electronic effects (inductive, mesomeric, conjugation)\n"
    "- Steric and geometric factors\n"
    "- Intramolecular interactions (hydrogen bonding, ring strain)\n"
    "- Molecular size, shape, and polarity considerations\n\n"
    "Be specific to the given property. Do NOT repeat the molecular identifiers. "
    "Keep the description to 3-5 sentences."
)

USER_PROMPT_TEMPLATE = (
    "{molecule_identifiers}"
    "Target property: {property_name}\n\n"
    "Describe the structural and electronic features of this molecule that are "
    "most relevant for predicting its {property_name}."
)

GENERAL_SYSTEM_PROMPT = (
    "You are a computational chemist. Given a molecule, provide a concise scientific "
    "description of its structural, electronic, and physicochemical features. Focus on:\n"
    "- Functional groups, their reactivity, and susceptibility to chemical or enzymatic degradation\n"
    "- Electronic effects (inductive, mesomeric, conjugation, aromaticity)\n"
    "- Hydrogen bonding capacity (number and strength of donor and acceptor sites)\n"
    "- Molecular polarity, lipophilicity/hydrophilicity balance, and polar surface area\n"
    "- Intermolecular interactions (van der Waals, dipole-dipole, pi-stacking)\n"
    "- Molecular size, weight, shape, symmetry, flexibility, and rotatable bonds\n"
    "- Volatility indicators and thermal stability\n\n"
    "Do NOT repeat the molecular identifiers. Keep the description to 3-5 sentences."
)

GENERAL_USER_PROMPT_TEMPLATE = (
    "{molecule_identifiers}\n"
    "Describe the key structural, electronic, and physicochemical features of this molecule."
)

# Environment variable names per provider
_ENV_KEYS = {
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def _detect_provider(model_name: str) -> str:
    """Detect the LLM provider from the model name.

    Args:
        model_name: Model identifier string.

    Returns:
        One of "gemini", "anthropic", "openai".

    Raises:
        ValueError: If the provider cannot be determined.
    """
    name = model_name.lower()
    if name.startswith("gemini"):
        return "gemini"
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    raise ValueError(
        f"Cannot detect provider from model name '{model_name}'. "
        f"Expected a name starting with 'gemini', 'claude', 'gpt', or 'o1'/'o3'/'o4'."
    )


def _smiles_to_inchi(smiles: str) -> Optional[str]:
    """Convert a SMILES string to InChI using RDKit.

    Args:
        smiles: SMILES string of the molecule.

    Returns:
        InChI string, or None if conversion fails.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToInchi(mol)


def _build_molecule_identifiers(
    smiles: Optional[str] = None,
    inchi: Optional[str] = None,
    iupac: Optional[str] = None,
) -> str:
    """Build the molecule identifiers block for the user prompt."""
    parts = []
    if smiles:
        parts.append(f"SMILES: {smiles}")
    if inchi:
        parts.append(f"InChI: {inchi}")
    if iupac:
        parts.append(f"IUPAC name: {iupac}")
    if not parts:
        raise ValueError("At least one molecular identifier must be provided.")
    return "\n".join(parts) + "\n"


class MolecularDescriber:
    """Generate property-relevant text descriptions of molecules using an LLM.

    Supports Google Gemini, Anthropic Claude, and OpenAI GPT models.
    The provider is auto-detected from the model name.

    Args:
        model_name: Model identifier. The provider is inferred from the name:
            - "gemini-..." → Google Gemini
            - "claude-..." → Anthropic Claude
            - "gpt-..." or "o1-..."/"o3-..."/"o4-..." → OpenAI
        api_key: API key for the provider. If None, reads from the
            corresponding environment variable (GEMINI_API_KEY,
            ANTHROPIC_API_KEY, or OPENAI_API_KEY).
        system_prompt: Custom system prompt. If None, uses the default.
        user_prompt_template: Custom user prompt for property-specific mode.
            Must contain ``{molecule_identifiers}`` and ``{property_name}``
            placeholders. If None, uses the default.
        general_user_prompt_template: Custom user prompt for general
            mode (property_name=None). Must contain
            ``{molecule_identifiers}`` placeholder. If None, uses the default.
        requests_per_minute: Rate limit for API calls.
        include_smiles: If True, include SMILES in the prompt (default True).
        include_inchi: If True, compute and include InChI in the prompt.
        include_iupac: If True, include IUPAC names from the DataFrame
            (requires an "iupac" column).

    Example:
        >>> # Gemini
        >>> describer = MolecularDescriber("gemini-3-flash-preview", api_key="...")
        >>> desc = describer.describe("CCO", "boiling point")
        >>>
        >>> # Claude
        >>> describer = MolecularDescriber("claude-sonnet-4-20250514", api_key="...")
        >>> desc = describer.describe("CCO", "boiling point")
        >>>
        >>> # OpenAI
        >>> describer = MolecularDescriber("gpt-4o", api_key="...")
        >>> desc = describer.describe("CCO", "boiling point")
    """

    def __init__(
        self,
        model_name: str = "gemini-3-flash-preview",
        api_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
        user_prompt_template: Optional[str] = None,
        general_user_prompt_template: Optional[str] = None,
        requests_per_minute: int = 60,
        include_smiles: bool = True,
        include_inchi: bool = False,
        include_iupac: bool = False,
    ) -> None:
        """Initialize the molecular describer.

        Args:
            model_name: LLM model identifier. The provider (Gemini, Claude,
                or OpenAI) is auto-detected from the name. Defaults to
                ``"gemini-3-flash-preview"``.
            api_key: API key for the detected provider. If ``None``, falls
                back to the appropriate environment variable
                (``GEMINI_API_KEY``, ``ANTHROPIC_API_KEY``, or
                ``OPENAI_API_KEY``).
            system_prompt: Override for the system prompt. Defaults to the
                module-level ``SYSTEM_PROMPT``.
            user_prompt_template: Property-specific user prompt template.
                Defaults to ``USER_PROMPT_TEMPLATE``.
            general_user_prompt_template: General-purpose user prompt
                template used when no property is provided. Defaults to
                ``GENERAL_USER_PROMPT_TEMPLATE``.
            requests_per_minute: Client-side rate limit. Defaults to 60.
            include_smiles: Whether to include SMILES in prompts.
            include_inchi: Whether to include InChI in prompts.
            include_iupac: Whether to include IUPAC names in prompts.

        Raises:
            ValueError: If no identifier is enabled or if no API key can be
                resolved.
        """
        import os

        self.model_name = model_name
        self.provider = _detect_provider(model_name)
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.user_prompt_template = user_prompt_template or USER_PROMPT_TEMPLATE
        self.general_user_prompt_template = general_user_prompt_template or GENERAL_USER_PROMPT_TEMPLATE
        self.min_interval = 60.0 / requests_per_minute
        self._last_request_time = 0.0
        self.include_smiles = include_smiles
        self.include_inchi = include_inchi
        self.include_iupac = include_iupac

        if not (include_smiles or include_inchi or include_iupac):
            raise ValueError("At least one identifier must be enabled: SMILES, InChI, or IUPAC.")

        if api_key is None:
            env_key = _ENV_KEYS[self.provider]
            api_key = os.environ.get(env_key)
            if api_key is None:
                raise ValueError(
                    f"No API key provided. Pass api_key or set {env_key} env var."
                )

        if self.provider == "gemini":
            import google.genai as genai
            self.client = genai.Client(api_key=api_key)
        elif self.provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
        elif self.provider == "openai":
            import openai
            self.client = openai.OpenAI(api_key=api_key)

        logger.info("Initialized MolecularDescriber with %s (%s)", model_name, self.provider)

    def _rate_limit(self) -> None:
        """Enforce rate limiting between API calls."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_time = time.time()

    def _call_llm(self, user_message: str) -> str:
        """Call the LLM API and return the response text.

        Args:
            user_message: The user prompt to send.

        Returns:
            The model's response text.
        """
        if self.provider == "gemini":
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=user_message,
                config={
                    "system_instruction": self.system_prompt,
                    "temperature": 0.3,
                },
            )
            return response.text.strip()

        elif self.provider == "anthropic":
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=512,
                temperature=0.3,
                system=self.system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
            return response.content[0].text.strip()

        elif self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model_name,
                temperature=0.3,
                max_tokens=512,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message},
                ],
            )
            return response.choices[0].message.content.strip()

        raise ValueError(f"Unknown provider: {self.provider}")

    def describe(
        self,
        smiles: str,
        property_name: Optional[str] = None,
        iupac: Optional[str] = None,
    ) -> str:
        """Generate a description for a single molecule.

        When *property_name* is provided, the description focuses on features
        relevant to that property.  When *property_name* is ``None``, a
        general-purpose description of the molecule's physicochemical features
        is generated instead.

        Args:
            smiles: SMILES string of the molecule.
            property_name: Target property (e.g., "logP", "boiling point").
                If ``None``, a general description is produced.
            iupac: IUPAC name of the molecule. Required when include_iupac=True.

        Returns:
            Text description of the molecule's features.
        """
        self._rate_limit()

        inchi = _smiles_to_inchi(smiles) if self.include_inchi else None
        identifiers = _build_molecule_identifiers(
            smiles=smiles if self.include_smiles else None,
            inchi=inchi,
            iupac=iupac,
        )

        if property_name is None:
            user_message = self.general_user_prompt_template.format(
                molecule_identifiers=identifiers,
            )
        else:
            user_message = self.user_prompt_template.format(
                molecule_identifiers=identifiers,
                property_name=property_name,
            )

        return self._call_llm(user_message)

    def describe_batch(
        self,
        smiles_list: list[str],
        property_name: Optional[str] = None,
        iupac_list: Optional[list[str]] = None,
        output_csv: Optional[str] = None,
        smiles_column: str = "isosmiles",
        description_column: str = "llm_description",
        skip_existing: bool = True,
    ) -> list[str]:
        """Generate descriptions for a list of molecules.

        Includes progress logging, error handling with retries, and optional
        CSV checkpointing so that interrupted runs can be resumed.

        Args:
            smiles_list: List of SMILES strings.
            property_name: Target property name.
            iupac_list: List of IUPAC names, one per molecule.
                Required when include_iupac=True.
            output_csv: If provided, save intermediate results to this CSV.
                Enables resumption of interrupted runs.
            smiles_column: Column name for SMILES in the output CSV.
            description_column: Column name for descriptions in the output CSV.
            skip_existing: If True and output_csv exists, skip molecules that
                already have descriptions.

        Returns:
            List of text descriptions, one per input SMILES.
        """
        if self.include_iupac and iupac_list is None:
            raise ValueError(
                "include_iupac=True but no iupac_list provided. "
                "Pass IUPAC names or set include_iupac=False."
            )

        descriptions: list[str] = [""] * len(smiles_list)
        existing: dict[str, str] = {}

        # Load existing descriptions if resuming
        if skip_existing and output_csv is not None:
            try:
                df_existing = pd.read_csv(output_csv)
                if description_column in df_existing.columns:
                    for _, row in df_existing.iterrows():
                        smi = row.get(smiles_column, "")
                        desc = row.get(description_column, "")
                        if pd.notna(smi) and pd.notna(desc) and desc != "":
                            existing[str(smi)] = str(desc)
                    logger.info(
                        "Loaded %d existing descriptions from %s",
                        len(existing), output_csv,
                    )
            except FileNotFoundError:
                pass

        n_total = len(smiles_list)
        n_skipped = 0
        n_failed = 0

        for i, smi in enumerate(smiles_list):
            # Skip if already described
            if smi in existing:
                descriptions[i] = existing[smi]
                n_skipped += 1
                continue

            iupac = iupac_list[i] if iupac_list is not None else None

            # Generate description with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    descriptions[i] = self.describe(smi, property_name, iupac=iupac)
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        wait = 2 ** (attempt + 1)
                        logger.warning(
                            "Retry %d/%d for %s: %s. Waiting %ds.",
                            attempt + 1, max_retries, smi, e, wait,
                        )
                        time.sleep(wait)
                    else:
                        logger.error("Failed to describe %s after %d attempts: %s",
                                     smi, max_retries, e)
                        descriptions[i] = ""
                        n_failed += 1

            # Progress logging
            done = i + 1 - n_skipped
            total_new = n_total - len(existing)
            if total_new > 0 and done % max(1, total_new // 10) == 0:
                logger.info("Progress: %d/%d new descriptions generated", done, total_new)

            # Periodic checkpoint
            if output_csv is not None and (i + 1) % 50 == 0:
                self._save_checkpoint(
                    smiles_list, descriptions, output_csv,
                    smiles_column, description_column,
                )

        # Final save
        if output_csv is not None:
            self._save_checkpoint(
                smiles_list, descriptions, output_csv,
                smiles_column, description_column,
            )

        logger.info(
            "Done: %d descriptions (%d skipped, %d failed)",
            n_total - n_skipped - n_failed, n_skipped, n_failed,
        )
        return descriptions

    def describe_dataframe(
        self,
        df: pd.DataFrame,
        property_name: Optional[str] = None,
        smiles_column: str = "isosmiles",
        description_column: str = "llm_description",
        output_csv: Optional[str] = None,
    ) -> pd.DataFrame:
        """Add LLM descriptions to an existing DataFrame.

        Args:
            df: DataFrame with a SMILES column. Must also contain an "iupac"
                column if include_iupac=True.
            property_name: Target property name.
            smiles_column: Name of the SMILES column.
            description_column: Name for the new description column.
            output_csv: Optional path for checkpointing.

        Returns:
            DataFrame with the new description column added.

        Raises:
            KeyError: If include_iupac=True and no "iupac" column is found.
        """
        smiles_list = df[smiles_column].tolist()

        iupac_list = None
        if self.include_iupac:
            if "iupac" not in df.columns:
                raise KeyError(
                    "include_iupac=True but no 'iupac' column found in DataFrame."
                )
            iupac_list = df["iupac"].tolist()

        descriptions = self.describe_batch(
            smiles_list, property_name,
            iupac_list=iupac_list,
            output_csv=output_csv,
            smiles_column=smiles_column,
            description_column=description_column,
        )
        df = df.copy()
        df[description_column] = descriptions
        return df

    @staticmethod
    def _save_checkpoint(
        smiles_list: list[str],
        descriptions: list[str],
        output_csv: str,
        smiles_column: str,
        description_column: str,
    ) -> None:
        """Save current progress to CSV."""
        df = pd.DataFrame({
            smiles_column: smiles_list,
            description_column: descriptions,
        })
        df.to_csv(output_csv, index=False)
        logger.debug("Checkpoint saved to %s", output_csv)


def main(argv=None) -> int:
    """Command line: describe every molecule of a CSV file."""
    import argparse

    p = argparse.ArgumentParser(description="Generate text descriptions of molecules with an LLM.")
    p.add_argument("input", help="CSV file with a SMILES column")
    p.add_argument("-o", "--output", required=True, help="output CSV (also the checkpoint for resuming)")
    p.add_argument("--model", required=True, help="LLM model name; the provider is detected from it")
    p.add_argument("--property", default=None,
                   help="target property to focus the description on (default: a general description)")
    p.add_argument("--smiles-column", default="isosmiles")
    p.add_argument("--description-column", default="llm_description")
    p.add_argument("--include-inchi", action="store_true", help="add the InChI to the prompt")
    p.add_argument("--include-iupac", action="store_true", help="add the IUPAC name (needs an 'iupac' column)")
    p.add_argument("--requests-per-minute", type=int, default=60)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = pd.read_csv(args.input)
    describer = MolecularDescriber(
        model_name=args.model,
        include_inchi=args.include_inchi,
        include_iupac=args.include_iupac,
        requests_per_minute=args.requests_per_minute,
    )
    df = describer.describe_dataframe(
        df,
        property_name=args.property,
        smiles_column=args.smiles_column,
        description_column=args.description_column,
        output_csv=args.output,
    )
    df.to_csv(args.output, index=False)
    print(f"{len(df)} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
