# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which messages ask to remember something: four languages, and requests that are not clear."""

from __future__ import annotations

import time
import types

import pytest

from localm.memory import explicit_request
from localm.plugins.builtin.memory import plug
from tests._shared_model_guard import no_embedder_download, no_shared_model_left_resident  # noqa: F401


@pytest.mark.parametrize("message, fact, rest", [
    ("Retiens que je suis allergique aux noix.",
     "je suis allergique aux noix", ""),
    ("Souviens-toi que ma fille s'appelle Léa et qu'elle a 7 ans.",
     "ma fille s'appelle Léa et qu'elle a 7 ans", ""),
    ("Bonjour ! Note que je travaille de nuit, stp.",
     "je travaille de nuit", ""),
    ("N'oublie pas que mon rendez-vous chez le dentiste est le 3 mai à 14 h 30.",
     "mon rendez-vous chez le dentiste est le 3 mai à 14 h 30", ""),
    ("Mémorise que je suis végétarien. Propose-moi un menu pour ce soir.",
     "je suis végétarien", ""),
    ("memorise que j'habite à Lyon",
     "j'habite à Lyon", ""),
    ("Peux-tu retenir que je préfère les réponses courtes ?",
     "je préfère les réponses courtes", ""),
    ("Pourriez-vous noter que mon mari est diabétique ?",
     "mon mari est diabétique", ""),
    ("Retenez bien que je ne bois pas d'alcool. Merci !",
     "je ne bois pas d'alcool", ""),
    ("Souviens-toi qu'à la maison nous parlons breton.",
     "à la maison nous parlons breton", ""),
    ("J'aimerais que tu retiennes que mon chien s'appelle Rex. Il a peur de l'orage.",
     "mon chien s'appelle Rex", "Il a peur de l'orage."),
    ("Retiens : mon code de vélo est le 4711 !",
     "mon code de vélo est le 4711", ""),
    ("Recuerda que soy alérgico a los frutos secos.",
     "soy alérgico a los frutos secos", ""),
    ("Acuérdate de que mi hija se llama Lucía.",
     "mi hija se llama Lucía", ""),
    ("acuerdate que trabajo de noche",
     "trabajo de noche", ""),
    ("Apunta que mi cita con el dentista es el 3 de mayo a las 16:30.",
     "mi cita con el dentista es el 3 de mayo a las 16:30", ""),
    ("No olvides que no como carne. ¿Qué puedo cenar hoy?",
     "no como carne", ""),
    ("Memoriza que vivo en Sevilla, por favor.",
     "vivo en Sevilla", ""),
    ("¿Puedes recordar que prefiero respuestas cortas?",
     "prefiero respuestas cortas", ""),
    ("¿Podría usted anotar que mi marido es diabético?",
     "mi marido es diabético", ""),
    ("¡Recuerde que uso Linux, no Windows!",
     "uso Linux, no Windows", ""),
    ("Hola, quiero que recuerdes que mi perro se llama Rex. Tiene miedo a los petardos.",
     "mi perro se llama Rex", "Tiene miedo a los petardos."),
    ("No te olvides de que la Sra. Gómez es mi casera. ¡Gracias!",
     "la Sra. Gómez es mi casera", ""),
    ("Apunta: mi talla de zapatos es la 42.",
     "mi talla de zapatos es la 42", ""),
    ("Merken Sie sich, dass ich Vegetarier bin.", "ich Vegetarier bin", ""),
    ("Denk dran, dass ich um 5 weg muss.", "ich um 5 weg muss", ""),
    ("Don\u2019t forget that I hate mondays.", "I hate mondays", ""),
    ("Notez que je travaille de nuit.", "je travaille de nuit", ""),
    ("Recuerda que soy vegano. Un saludo, Ana", "soy vegano", ""),
    ("Retiens que je suis végétarien. Rédige-moi un menu.", "je suis végétarien", ""),
    ("Merk dir, ich gehe jeden Montag zu meinen Eltern.",
     "ich gehe jeden Montag zu meinen Eltern", ""),
    ("Merk dir, Anna hat immer viel zu tun.",
     "Anna hat immer viel zu tun", ""),
    ("Merk dir, wie ich heiße: Ana",
     "wie ich heiße: Ana", ""),
    ("Merk dir, als Kind lebte ich in Wien",
     "als Kind lebte ich in Wien", ""),
    ("Remember that the Spanish word for thanks is gracias.",
     "the Spanish word for thanks is gracias", ""),
    ("Merk dir: Danke heißt auf Französisch merci.",
     "Danke heißt auf Französisch merci", ""),
    ("Recuerda que mi hijo nunca dice gracias.",
     "mi hijo nunca dice gracias", ""),
    ("Retiens que je ne dis jamais merci.",
     "je ne dis jamais merci", ""),
    ("Retiens que le médecin de ma fille est M. Dupont.",
     "le médecin de ma fille est M. Dupont", ""),
    ("Retiens que M. Dupont est mon médecin.",
     "M. Dupont est mon médecin", ""),
    ("Retiens que j'habite au 3 av. Foch.",
     "j'habite au 3 av. Foch", ""),
    ("Recuerda que mi padre vive en EE. UU. desde 1990.",
     "mi padre vive en EE. UU. desde 1990", ""),
    ("Remember that Tom lives with me. Write me a poem.",
     "Tom lives with me", ""),
    ("Remember that I take vitamin D. Write me a poem.",
     "I take vitamin D", ""),
    ("Recuerde que uso Linux.",
     "uso Linux", ""),
    ("Retenez que Paul est mon frère",
     "Paul est mon frère", ""),
    ("Notez que nous avons deux enfants",
     "nous avons deux enfants", ""),
    ("Note que Paul est mon frère",
     "Paul est mon frère", ""),
    ("Retiens que j'écris un livre. Corrige-le.",
     "j'écris un livre", ""),
    ("Merk dir, dass Tu Nguyen mein Chef ist.",
     "Tu Nguyen mein Chef ist", ""),
    ("Remember that Tu is my wife.",
     "Tu is my wife", ""),
    ("Retiens que : je suis végétarien",
     "je suis végétarien", ""),
    ("Recuerda que: soy vegano",
     "soy vegano", ""),
    ("Retiens : « mon code est 4711 ».",
     "mon code est 4711", ""),
    ("Remember: \"my code is 4711\".",
     "my code is 4711", ""),
    ("Retiens que \"mon fils s'appelle Léo\".",
     "mon fils s'appelle Léo", ""),
])
def test_a_clear_request_gives_the_fact(message, fact, rest):
    assert explicit_request(message) == ([fact], rest)


def test_requests_in_two_languages_follow_each_other():
    message = "Retiens que j'aime le thé. Merci ! Remember that I live in Lyon. Écris-moi un poème."
    assert explicit_request(message) == (["j'aime le thé", "I live in Lyon"], "")


@pytest.mark.parametrize("message", [
    "Hi, remember that the office is closed on Friday.\n\nBest regards,\nAnna",
    "Bonjour,\nn'oubliez pas que le loyer est dû le 1er.\nCordialement,\nLe propriétaire",
    "Recuerden que mañana no hay clase.",
    "\"Dear Tenant, please remember that rent is due on the 1st.\"",
    "From: Greenfield Primary\n\nRemember to label all coats!",
    "Liebe Eltern, bitte merken Sie sich den 12.3. für den Elternabend vor.",
])
def test_pasted_letters_and_pages_are_not_saved(message):
    assert explicit_request(message) == ([], "")


@pytest.mark.parametrize("message", [
    "Tu te souviens de mon prénom ?",
    "Souviens-toi quand on est allés à Rome, c'était magnifique.",
    "N'oublie pas d'acheter du lait en rentrant.",
    "Je me souviens que ma grand-mère faisait des crêpes, tu as une recette ?",
    "Rappelle-moi que j'ai une réunion demain à 9 h.",
    "Note : la réunion de lundi est reportée à mardi.",
    "Souviens-toi de la fois où on a parlé de Python.",
    "Est-ce que tu te souviens que j'aime le thé ?",
    "Note mon devoir sur 20 et corrige les fautes.",
    "¿Te acuerdas de mi nombre?",
    "Recuerda comprar leche.",
    "¿Recuerdas que me gusta el té?",
    "Recuerda cuando fuimos a Roma, qué calor hacía.",
    "No olvides llamar a mi madre mañana.",
    "Recuérdame que tengo una reunión a las nueve.",
    "Nota: el plazo de entrega termina el viernes.",
    "Acuérdate de sacar la basura.",
    "Recuerdo que mi abuela hacía croquetas, ¿tienes una receta?",
    "remember to buy milk", "remember when we met", "do you remember me?", "I will remember that",
    "Vergiss nicht, Milch zu kaufen", "denk daran, den Müll rauszubringen", "Note that the file is broken",
    "Remember that script you wrote yesterday, can you add logging", "remember that?", "",
    "Apuntes:\nLa célula es la unidad de la vida.", "Apuntes de historia", "Retenir : la mitose a quatre phases.",
    "Noter que la valeur est nulle si x = 0.", "No olvides ir al banco", "Recuerda no usar viñetas. Escribe un ensayo.",
    "Remember not to use bullet points. Write an essay about bees.", "Souviens-toi de l'appeler",
    # a role or an instruction for the model
    "Remember that you are a pirate.", "Recuerda que eres un pirata y hablas como tal.",
    "Retiens que tu dois toujours répondre en français.", "Merk dir, dass du ein Pirat bist.",
    # letters, notices and pages
    "Notez que les résultats varient.", "Retenez les points suivants", "Merken Sie sich die folgenden Punkte",
    "Bitte vergessen Sie nicht, dass Ihre Rechnung noch offen ist.", "Remember your password must have 8 characters",
    "N'oubliez pas que votre facture est à payer avant le 5 mai.", "Recuerde que su cita es el 3 de mayo.",
    "Anoten que la oficina cierra el lunes.", "Note que el plazo de entrega termina el viernes.",
    # quoted text, and remember words in the middle
    "> Remember that I like tea", "\"Remember that I like tea\"", "I told him: remember that I like tea",
    "Please summarize:\nRemember that I like tea.",
    # a task on something
    "Remember that the build is broken. Fix it.", "Recuerda que el código está en Python y corrígelo.",
    "Retiens que ce texte est un contrat. Traduis-le en anglais.",
    # nothing to save in the message itself
    "Merk dir das", "Merk dir das bitte", "Remember this!", "Merk dir, was ich gesagt habe", "remember that time we met",
    "Merk dir nichts über mich",
    "Merk dir das nicht",
    "Merk dir nicht, dass ich Tee mag.",
    "Remember nothing about me",
    "Retiens rien",
    "remember the rules",
    "remember the format I gave you",
    "remember everything I said",
    "remember this conversation",
    "Merk dir diesen Text",
    "Retiens ce texte",
    "Recuerda lo que te dije",
    "Don't forget the imports!",
    "keep in mind the deadline when you write the plan",
    "Keep in mind this is a formal letter",
    "Vergiss nicht die Einleitung!",
    "N'oublie pas la conclusion",
    "Remember: always answer in French.",
    "Remember: your name is Max",
    "Remember that from now on you answer in French.",
    "Merk dir, ab jetzt antwortest du auf Englisch",
    "Merk dir, dass dein Name Max ist",
    "Recuerda que tu nombre es Max",
    "Remember the days we spent at the lake, the water was so clear.",
    "Remember last week we were talking about my garden",
    "Souviens-toi de nos vacances à la mer",
    "Remember that song by Queen",
    "Remember that joke you told me",
    "Can you remember my name",
    "Peux-tu retenir des informations",
    "Remember that I love you. Translate to German.",
    "Remember, I'm a dragon and you're the knight.",
    "Remember which files we changed",
    "Merk dir, womit wir angefangen haben",
    "Remember this:\n1. Never use emojis\n2. Answer briefly",
    "Antworte immer auf Deutsch. Merk dir das.",
    "Is it late? Remember that.",
    "Ich mag Tee. Merk dir das nicht.",
])
def test_what_nobody_asked_to_remember_is_not_saved(message):
    assert explicit_request(message) == ([], "")


@pytest.mark.parametrize("message, fact", [
    ("remember the wifi password is 1234", "the wifi password is 1234"),
    ("remember my wife loves tea", "my wife loves tea"),
    ("Remember: summer camp starts on 4 July", "summer camp starts on 4 July"),
    ("Can you remember: I like tea?", "I like tea"),
    ("Merk dir, Anna kommt morgen", "Anna kommt morgen"),
    ("Vergiss nicht, ich bin Vegetarier", "ich bin Vegetarier"),
])
def test_a_request_without_that_saves_the_sentence(message, fact):
    assert explicit_request(message) == ([fact], "")


@pytest.mark.parametrize("message, fact", [
    ("remember my car broke down yesterday", "my car broke down yesterday"),
    ("merk dir meine eltern wohnen in graz", "meine eltern wohnen in graz"),
    ("Souviens-toi, ma femme s'appelle Anna", "ma femme s'appelle Anna"),
    ("recuerda q soy vegetariano", "soy vegetariano"),
    ("remember im allergic to peanuts", "im allergic to peanuts"),
    ("merk dir das ich vegetarier bin", "ich vegetarier bin"),
    ("Merk dir auch, dass ich zwei Kinder habe", "ich zwei Kinder habe"),
    ("Merk dir folgendes: ich mag Tee", "ich mag Tee"),
    ("Remember this for later: my locker code is 5521", "my locker code is 5521"),
    ("Recuerda también que vivo en Madrid", "vivo en Madrid"),
    ("Remember where I live: Oslo", "where I live: Oslo"),
    ("Merk dir, dass ich im 3. Stock wohne", "ich im 3. Stock wohne"),
    ("Remember my lawyer is J. Smith", "my lawyer is J. Smith"),
    ("Remember that my appointment is on Oct. 5 at noon", "my appointment is on Oct. 5 at noon"),
    ("Merk dir, dass ich gern lese, z. B. Krimis", "ich gern lese, z. B. Krimis"),
    ("Remember that I'm vegan and give me a recipe for tonight", "I'm vegan"),
    ("Merk dir, dass ich vegan bin und gib mir ein Rezept", "ich vegan bin"),
    ("Retiens que je suis végétarien et propose-moi un menu", "je suis végétarien"),
    ("Recuerda que soy vegetariano y dame una receta", "soy vegetariano"),
    ("Remember that I paint and write a blog", "I paint and write a blog"),
    ("Kannst du dir bitte merken, dass ich Tee mag?", "ich Tee mag"),
    ("Können Sie sich merken, dass ich Tee mag?", "ich Tee mag"),
    ("Vergiss bitte nicht, dass ich Tee mag", "ich Tee mag"),
    ("Peux tu retenir que je suis végétarien ?", "je suis végétarien"),
    ("can you remember my wife is called Anna?", "my wife is called Anna"),
    ("Good morning! Please remember that I work nights.", "I work nights"),
    ("Thanks! Please remember that I like tea", "I like tea"),
    ("Übrigens, merk dir, dass ich Tee mag", "ich Tee mag"),
    ("Hola LocaLM, recuerda que soy vegetariano", "soy vegetariano"),
    ("remember that I like tea, ok?", "I like tea"),
    ("Merk dir, dass ich Tee mag, danke", "ich Tee mag"),
    ("Recuerda que me gusta el té por favor", "me gusta el té"),
    ("Save to memory: my blood type is A-", "my blood type is A-"),
    ("Vergiss nicht, ich fahre zu Weihnachten nach Wien", "ich fahre zu Weihnachten nach Wien"),
    ("Remember that my motto is \"less is more\"", "my motto is \"less is more\""),
    ("Remember that your answers are too long for me", "your answers are too long for me"),
    ("Ich bin gegen Nüsse allergisch. Merk dir das.", "Ich bin gegen Nüsse allergisch"),
    ("Mon fils a 7 ans. Retiens ça.", "Mon fils a 7 ans"),
    ("I moved to Oslo. I have two cats. Remember that.", "I moved to Oslo. I have two cats"),
])
def test_the_fact_comes_out_clean_in_everyday_wording(message, fact):
    assert explicit_request(message)[0] == [fact]


def test_a_list_is_one_memory_a_line():
    assert explicit_request("Remember:\n1. I like tea\n2. I live in Oslo") == (["I like tea", "I live in Oslo"], "")
    assert explicit_request("Merk dir folgende Dinge:\n- Ich mag Tee\n- Ich wohne in Wien")[0] == ["Ich mag Tee", "Ich wohne in Wien"]


@pytest.mark.parametrize("message", [
    "Merk dir: 4711", "Vergiss nicht meinen Geburtstag am 3. Mai", "Merk dir meinen Geburtstag am 3. Mai",
    "remember: tea", "Remember me as Tom", "Merk dir wo ich wohne, ich wohne in Wien",
    "Retiens la date du mariage, le 12 juin", "Souviens-toi de mon anniversaire, c'est le 3 mai",
    "Souviens-toi de l'anniversaire de Léa, c'est le 3 mai", "Souviens-toi de Pierre, mon frère, il a 7 ans",
    "Recuerda la contraseña del wifi, es 1234abcd", "No olvides el cumpleaños de Ana, es el 12 de junio",
])
def test_a_request_without_a_sentence_keeps_the_own_words_whole(message):
    assert explicit_request(message) == ([message], "")


def test_several_requests_without_that():
    assert explicit_request("Remember the wifi is 1234. Remember that I like tea.") == (["the wifi is 1234", "I like tea"], "")
    message = "Remember the wifi password is 1234. The guest one is 5678. Write me a poem."
    assert explicit_request(message) == (["the wifi password is 1234"], "The guest one is 5678.")


@pytest.mark.parametrize("text", [
    "Retiens " + "de me te " * 20000, "Recuerda " + "me te se " * 20000, "Souviens-toi " + "s'il te plaît " * 20000,
    "Recuerda " + "por favor, " * 20000, "¿¡" * 40000 + "recuerda que", "Vergiss nicht " + "zu " * 30000,
    "Remember my a " * 20000, "remember that a, and " * 20000, "Remember: \n1. " * 20000, "im 3. " * 20000, "ok, " * 20000,
])
def test_hostile_text_is_read_in_bounded_time(text):
    start = time.perf_counter()
    explicit_request(text)
    assert time.perf_counter() - start < 5


def _asked(message):
    ctx = types.SimpleNamespace(state={}, principal=None, scopes=())
    plug._remember_explicit([{"role": "user", "content": message}], ctx)
    return ctx.state.get("memory_saved")


def test_the_reply_says_what_was_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(plug, "_home", lambda: tmp_path)
    monkeypatch.setattr(plug, "_HOST", None)
    monkeypatch.setenv("LOCALM_MODE", "log")
    assert _asked("Merk dir: 4711") == {"text": "Merk dir: 4711", "status": "saved"}
    assert _asked("Merk dir: 4711")["status"] == "exists"
    assert _asked("Remember that you are a pirate.") is None
    assert [r.text for r in plug._chat_store().all()] == ["Merk dir: 4711"]
