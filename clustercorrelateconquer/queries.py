import os


def never_cohort_query() -> str:
    """Survey data for participants who reported never using street opioids (controls)."""
    cdr = os.environ["WORKSPACE_CDR"]
    return f"""
    SELECT
        answer.person_id,
        answer.survey_datetime,
        answer.survey,
        answer.question_concept_id,
        answer.question,
        answer.answer_concept_id,
        answer.answer,
        answer.survey_version_concept_id,
        answer.survey_version_name
    FROM `{cdr}.ds_survey` answer
    WHERE answer.PERSON_ID IN (
        SELECT DISTINCT person_id
        FROM `{cdr}.cb_search_person` cb_search_person
        WHERE cb_search_person.person_id IN (
            SELECT criteria.person_id
            FROM (
                SELECT DISTINCT person_id, entry_date, concept_id
                FROM `{cdr}.cb_search_all_events`
                WHERE concept_id IN (1585692)
                  AND is_standard = 0
                  AND value_source_concept_id IN (1585693)
            ) criteria
        )
    )
    """


def street_opioids_query() -> str:
    """Survey data for participants who reported once-or-twice, monthly, weekly, or daily street opioid use (cases)."""
    cdr = os.environ["WORKSPACE_CDR"]
    return f"""
    SELECT
        answer.person_id,
        answer.survey_datetime,
        answer.survey,
        answer.question_concept_id,
        answer.question,
        answer.answer_concept_id,
        answer.answer,
        answer.survey_version_concept_id,
        answer.survey_version_name
    FROM `{cdr}.ds_survey` answer
    WHERE answer.PERSON_ID IN (
        SELECT DISTINCT person_id
        FROM `{cdr}.cb_search_person` cb_search_person
        WHERE cb_search_person.person_id IN (
            SELECT criteria.person_id
            FROM (
                SELECT DISTINCT person_id, entry_date, concept_id
                FROM `{cdr}.cb_search_all_events`
                WHERE (
                    (concept_id IN (1585692) AND is_standard = 0 AND value_source_concept_id IN (1585694))
                    OR (concept_id IN (1585692) AND is_standard = 0 AND value_source_concept_id IN (1585695))
                    OR (concept_id IN (1585692) AND is_standard = 0 AND value_source_concept_id IN (1585696))
                    OR (concept_id IN (1585692) AND is_standard = 0 AND value_source_concept_id IN (1585697))
                )
            ) criteria
        )
    )
    """
