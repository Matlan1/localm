# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which messages ask to remember something: four languages, and requests that are not clear."""

from __future__ import annotations

import time
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.memory import read_request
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
    assert read_request(message) == ([fact], rest, None)


def test_requests_in_two_languages_follow_each_other():
    message = "Retiens que j'aime le thé. Merci ! Remember that I live in Lyon. Écris-moi un poème."
    assert read_request(message) == (["j'aime le thé", "I live in Lyon"], "", None)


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
])
def test_what_is_no_request_gets_neither_a_fact_nor_a_line(message):
    assert read_request(message) == ([], "", None)


@pytest.mark.parametrize("message, text", [
    ("Retiens la date du mariage, le 12 juin.", "Retiens la date du mariage, le 12 juin"),
    ("Retiens que tu dois toujours répondre en français.", "tu dois toujours répondre en français"),
    ("Souviens-toi de mon anniversaire, c'est le 3 mai.", "Souviens-toi de mon anniversaire, c'est le 3 mai"),
    ("Recuerda que eres un pirata y hablas como tal.", "eres un pirata y hablas como tal"),
    ("Recuerda la contraseña del wifi, es 1234abcd.", "Recuerda la contraseña del wifi, es 1234abcd"),
    ("No olvides el cumpleaños de Ana, es el 12 de junio.", "No olvides el cumpleaños de Ana, es el 12 de junio"),
    ("remember the wifi password is 1234", "the wifi password is 1234"),
    ("Remember that you are a pirate.", "you are a pirate"),
    ("Remember that the build is broken. Fix it.", "the build is broken"),
    ("Remember: summer camp starts on 4 July", "summer camp starts on 4 July"),
    ("Can you remember: I like tea?", "I like tea"),
    ("Merk dir: 4711", "Merk dir: 4711"),
    ("Merk dir, was ich gesagt habe", "Merk dir, was ich gesagt habe"),
    ("Vergiss nicht meinen Geburtstag am 3. Mai", "Vergiss nicht meinen Geburtstag am 3. Mai"),
    ("Notez que les résultats varient.", "les résultats varient"),
    ("Souviens-toi de l'anniversaire de Léa, c'est le 3 mai.", "Souviens-toi de l'anniversaire de Léa, c'est le 3 mai"),
    ("Souviens-toi de Pierre, mon frère, il a 7 ans.", "Souviens-toi de Pierre, mon frère, il a 7 ans"),
    ("remember the milk", "remember the milk"),
    ("Bitte vergessen Sie nicht, dass Ihre Rechnung noch offen ist.", "Ihre Rechnung noch offen ist"),
    ("N'oubliez pas que votre facture est à payer avant le 5 mai.", "votre facture est à payer avant le 5 mai"),
    ("Recuerde que su cita es el 3 de mayo.", "su cita es el 3 de mayo"),
    ("Anoten que la oficina cierra el lunes.", "la oficina cierra el lunes"),
    ("Note que el plazo de entrega termina el viernes.", "el plazo de entrega termina el viernes"),
    ("Recuerda que el código está en Python y corrígelo.", "el código está en Python y corrígelo"),
    ("Merk dir das bitte", ""), ("Remember this!", ""),
])
def test_an_unclear_request_gives_the_text_behind_the_remember_words(message, text):
    assert read_request(message) == ([], "", text)


def test_the_text_of_an_unclear_request_is_not_cut():
    long = "the plan is this " + "and one more point " * 400
    assert read_request("Remember " + long)[2] == long.strip()


def test_what_an_unclear_request_goes_on_with_is_named():
    message = "Remember the wifi password is 1234. The guest one is 5678. Write me a poem."
    assert read_request(message) == ([], "The guest one is 5678.", "the wifi password is 1234")


@pytest.mark.parametrize("text", [
    "Retiens " + "de me te " * 20000, "Recuerda " + "me te se " * 20000, "Souviens-toi " + "s'il te plaît " * 20000,
    "Recuerda " + "por favor, " * 20000, "¿¡" * 40000 + "recuerda que", "Vergiss nicht " + "zu " * 30000,
])
def test_hostile_text_is_read_in_bounded_time(text):
    start = time.perf_counter()
    read_request(text)
    assert time.perf_counter() - start < 5


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(plug, "_home", lambda: tmp_path)
    monkeypatch.setattr(plug, "_HOST", None)
    monkeypatch.setenv("LOCALM_MODE", "log")
    app = FastAPI()
    app.include_router(plug._router)
    return TestClient(app)


def _asked(message):
    ctx = types.SimpleNamespace(state={}, principal=None, scopes=())
    plug._remember_explicit([{"role": "user", "content": message}], ctx)
    return ctx.state.get("memory_saved")


def test_an_unclear_message_is_told_saved_by_the_button_and_then_known(client):
    message = "Remember the wifi password is 1234. Write me a poem."
    assert _asked(message) == {"text": "the wifi password is 1234", "status": "not_understood"}
    assert plug._chat_store().all() == []
    told = {"saved": {"text": "the wifi password is 1234", "status": "saved"}}
    assert client.post("/api/memory/from-message", json={"text": message}).json() == told
    assert client.post("/api/memory/from-message", json={"text": message}).json()["saved"]["status"] == "exists"
    two = client.post("/api/memory/from-message", json={"text": "Remember the door is red. The key is blue."}).json()["saved"]
    assert two == {"text": "the door is red", "status": "saved", "rest": {"text": "The key is blue."}}
    assert [r.text for r in plug._chat_store().all()] == ["the wifi password is 1234", "the door is red"]
    assert _asked(message) == {"text": "the wifi password is 1234", "status": "exists"}


def test_the_button_saves_the_whole_text(client):
    long = "the plan is this " + "and one more point " * 60
    client.post("/api/memory/from-message", json={"text": "Remember " + long})
    assert [r.text for r in plug._chat_store().all()] == [long.strip()]


def test_nothing_to_save_and_privacy_mode_are_refused(client, monkeypatch):
    assert client.post("/api/memory/from-message", json={"text": "Merk dir das"}).status_code == 400
    assert client.post("/api/memory/from-message", json={"text": "Write me a poem."}).status_code == 400
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    assert client.post("/api/memory/from-message", json={"text": "Remember the wifi is 1234"}).status_code == 403
    assert plug._chat_store().all() == []
