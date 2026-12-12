# Built-in rule sets

Copied into the app home's `models/rule_based/` on the first start when a model of that name is not there yet (a model you
made or changed is never replaced). Only the definitions (`rules.yaml`, `example.txt`): each machine builds the Spark model
itself (Build on the rule page, or any pipeline that uses it), so it always matches that machine's Spark NLP version.

| model | label | what it finds |
|---|---|---|
| date_matcher | DATE | dates in many formats (numeric, month names, partial dates, seasons) |
| email_matcher | EMAIL | e-mail addresses, also with spaces around @ and . |
| hospital_regex_matcher | HOSPITAL | names ending in Hospital, Medical Center, Clinic, Labs, Laboratories, Institute, or before Emergency Room |
| name_regex_matcher | NAME | names after cue words (Dr, Mr, signed / reviewed by, Author:, Patient:) or before RN / MD / APRN |
| phone_matcher | PHONE | phone, fax, pager and extension numbers |
