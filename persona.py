from dataclasses import dataclass

import pandas as pd


@dataclass
class Persona:
    uuid: str
    professional_persona: str
    sports_persona: str
    arts_persona: str
    travel_persona: str
    culinary_persona: str
    persona: str
    cultural_background: str
    skills_and_expertise: str
    skills_and_expertise_list: str
    hobbies_and_interests: str
    hobbies_and_interests_list: str
    career_goals_and_ambitions: str
    sex: str
    age: str
    marital_status: str
    education_level: str
    occupation: str
    zone: str
    region: str
    country: str

    @classmethod
    def from_data_row(cls, row: pd.Series) -> "Persona":
        return cls(
            uuid=row["uuid"],
            professional_persona=row["professional_persona"],
            sports_persona=row["sports_persona"],
            arts_persona=row["arts_persona"],
            travel_persona=row["travel_persona"],
            culinary_persona=row["culinary_persona"],
            persona=row["persona"],
            cultural_background=row["cultural_background"],
            skills_and_expertise=row["skills_and_expertise"],
            skills_and_expertise_list=row["skills_and_expertise_list"],
            hobbies_and_interests=row["hobbies_and_interests"],
            hobbies_and_interests_list=row["hobbies_and_interests_list"],
            career_goals_and_ambitions=row["career_goals_and_ambitions"],
            sex=row["sex"],
            age=row["age"],
            marital_status=row["marital_status"],
            education_level=row["education_level"],
            occupation=row["occupation"],
            zone=row["zone"],
            region=row["region"],
            country=row["country"],
        )

    def to_context(self) -> str:
        lines = [
            f"Professional Persona: {self.professional_persona}",
            f"Sports Persona: {self.sports_persona}",
            f"Arts Persona: {self.arts_persona}",
            f"Travel Persona: {self.travel_persona}",
            f"Culinary Persona: {self.culinary_persona}",
            f"Persona: {self.persona}",
            f"Cultural Background: {self.cultural_background}",
            f"Skills and Expertise: {self.skills_and_expertise}",
            f"Skills and Expertise List: {self.skills_and_expertise_list}",
            f"Hobbies and Interests: {self.hobbies_and_interests}",
            f"Hobbies and Interests List: {self.hobbies_and_interests_list}",
            f"Career Goals and Ambitions: {self.career_goals_and_ambitions}",
            f"Sex: {self.sex}",
            f"Age: {self.age}",
            f"Marital Status: {self.marital_status}",
            f"Education Level: {self.education_level}",
            f"Occupation: {self.occupation}",
            f"Zone: {self.zone}",
            f"Region: {self.region}",
            f"Country: {self.country}",
        ]
        return "\n".join(lines)


def create_persona_documents(df: pd.DataFrame):
    """Builds one retrievable Document per persona row (used only at index time)."""
    from langchain_core.documents import Document

    documents = []
    for _, row in df.iterrows():
        persona = Persona.from_data_row(row)
        context = persona.to_context()
        documents.append(Document(page_content=context, metadata={"persona_id": row["uuid"]}))
    return documents
