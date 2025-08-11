import os
import logging
from flask import Flask, render_template, request, jsonify, session
from werkzeug.middleware.proxy_fix import ProxyFix
from gigachat_model import GigaChatModel
from qwen_image_service import QwenImageService
from semantic_search_service import SemanticSearchService

# Setup logging
logging.basicConfig(level=logging.DEBUG)

# Create Flask app
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "your-secret-key-here")
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)

# Initialize GigaChat model, Qwen-Image service, and semantic search
ai_model = GigaChatModel()
image_service = QwenImageService()

# Initialize semantic search service
try:
    semantic_service = SemanticSearchService()
    # Initialize with sample data for demonstration
    semantic_service.initialize_with_sample_data()
    logging.info("Семантический поиск успешно инициализирован")
except Exception as e:
    semantic_service = None
    logging.error(f"Ошибка инициализации семантического поиска: {e}")

@app.route('/')
def index():
    """Главная страница чата"""
    if 'chat_history' not in session:
        session['chat_history'] = []
    return render_template('chat.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """API endpoint для отправки сообщений в чат"""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Сообщение не может быть пустым'}), 400
        
        # Получаем историю чата из сессии
        if 'chat_history' not in session:
            session['chat_history'] = []
        
        # Добавляем сообщение пользователя в историю
        session['chat_history'].append({
            'role': 'user',
            'content': user_message
        })
        
        # Проверяем, не запрос ли это на семантический поиск
        if semantic_service and is_semantic_search_request(user_message):
            # Выполняем семантический поиск
            search_results = semantic_service.semantic_search(
                extract_search_query(user_message),
                limit=5
            )
            
            if search_results:
                # Формируем контекст из найденных документов
                context = "\n\n".join([
                    f"📄 {result['title'] or 'Документ'}: {result['content'][:200]}..."
                    for result in search_results[:3]
                ])
                
                # Добавляем контекст к запросу
                enhanced_message = f"""Используя следующую информацию из базы знаний:

{context}

Ответь на вопрос: {user_message}"""
                
                # Получаем ответ от AI с контекстом
                ai_response = ai_model.generate_response(
                    enhanced_message,
                    session['chat_history'][:-1]  # Исключаем текущее сообщение
                )
                
                # Добавляем информацию о поиске к ответу
                search_info = f"\n\n🔍 Найдено в базе знаний: {len(search_results)} документов"
                if search_results:
                    search_info += f"\n📊 Релевантность: {search_results[0]['similarity_score']:.2%}"
                
                response_data = {
                    'response': ai_response + search_info,
                    'search_results': [
                        {
                            'title': result['title'],
                            'content': result['content'][:150] + "...",
                            'category': result['category'],
                            'similarity': f"{result['similarity_score']:.2%}"
                        } for result in search_results[:3]
                    ]
                }
                
                # Добавляем ответ в историю
                session['chat_history'].append({
                    'role': 'assistant',
                    'content': ai_response + search_info
                })
                
                session.modified = True
                return jsonify(response_data)
            
        # Проверяем, не запрос ли это на генерацию изображения
        elif image_service.is_image_generation_request(user_message):
            # Извлекаем промпт для генерации изображения
            image_prompt = image_service.extract_image_prompt(user_message)
            
            # Генерируем изображение
            image_result = image_service.generate_image(image_prompt)
            
            if image_result['success']:
                response_message = image_result['message']
                
                # Добавляем специальный ответ с изображением
                session['chat_history'].append({
                    'role': 'assistant',
                    'content': response_message,
                    'type': 'image',
                    'image_url': image_result['image_url'],
                    'prompt': image_result['prompt'],
                    'service': image_result['service']
                })
                
                session.modified = True
                
                logging.info(f"Отправляю изображение: {image_result['image_url']}")
                
                return jsonify({
                    'response': response_message,
                    'type': 'image',
                    'image_url': image_result['image_url'],
                    'prompt': image_result['prompt'],
                    'service': image_result['service'],
                    'status': 'success'
                })
            else:
                error_message = image_result['message']
                session['chat_history'].append({
                    'role': 'assistant',
                    'content': error_message
                })
                
                session.modified = True
                
                return jsonify({
                    'response': error_message,
                    'status': 'error'
                })
        
        # Обычная генерация текстового ответа от AI
        ai_response = ai_model.generate_response(user_message, session['chat_history'])
        
        # Добавляем ответ AI в историю
        session['chat_history'].append({
            'role': 'assistant',
            'content': ai_response
        })
        
        # Ограничиваем историю последними 20 сообщениями для экономии памяти
        if len(session['chat_history']) > 20:
            session['chat_history'] = session['chat_history'][-20:]
        
        session.modified = True
        
        return jsonify({
            'response': ai_response,
            'status': 'success'
        })
        
    except Exception as e:
        logging.error(f"Ошибка при обработке сообщения: {str(e)}")
        return jsonify({
            'error': 'Произошла ошибка при генерации ответа. Попробуйте еще раз.',
            'status': 'error'
        }), 500

@app.route('/api/clear', methods=['POST'])
def clear_chat():
    """Очистка истории чата"""
    session['chat_history'] = []
    session.modified = True
    return jsonify({'status': 'success', 'message': 'История чата очищена'})

@app.route('/api/history', methods=['GET'])
def get_history():
    """Получение истории чата"""
    history = session.get('chat_history', [])
    return jsonify({'history': history})

@app.route('/api/model_status', methods=['GET'])
def model_status():
    """Проверка статуса модели"""
    status = ai_model.get_status()
    return jsonify(status)

@app.route('/api/image_status', methods=['GET'])  
def image_status():
    """Проверка статуса сервиса генерации изображений"""
    status = image_service.get_service_status()
    return jsonify(status)

def is_semantic_search_request(message):
    """
    Определяет, является ли сообщение запросом на семантический поиск
    """
    search_keywords = [
        'найди', 'поиск', 'найти информацию', 'что известно о', 'расскажи о',
        'есть ли данные', 'что ты знаешь о', 'информация о', 'данные о',
        'покажи', 'найди документы', 'поищи', 'найди в базе', 'есть ли в базе'
    ]
    
    message_lower = message.lower()
    return any(keyword in message_lower for keyword in search_keywords)

def extract_search_query(message):
    """
    Извлекает поисковый запрос из сообщения пользователя
    """
    # Удаляем команды поиска
    commands_to_remove = [
        'найди', 'поиск', 'найти информацию о', 'что известно о',
        'расскажи о', 'есть ли данные о', 'что ты знаешь о',
        'информация о', 'данные о', 'покажи', 'найди документы о',
        'поищи', 'найди в базе', 'есть ли в базе'
    ]
    
    query = message.strip()
    for command in commands_to_remove:
        query = query.replace(command, '', 1).strip()
    
    # Убираем лишние знаки препинания в начале
    query = query.lstrip(',:.-?! ')
    
    return query if query else message

@app.route('/api/semantic_search', methods=['POST'])
def semantic_search_api():
    """API endpoint для прямого семантического поиска"""
    try:
        if not semantic_service:
            return jsonify({'error': 'Семантический поиск недоступен'}), 503
        
        data = request.get_json()
        query = data.get('query', '').strip()
        limit = data.get('limit', 5)
        
        if not query:
            return jsonify({'error': 'Запрос не может быть пустым'}), 400
        
        # Выполняем поиск
        results = semantic_service.semantic_search(query, limit=limit)
        
        return jsonify({
            'query': query,
            'results': results,
            'count': len(results)
        })
        
    except Exception as e:
        logging.error(f"Ошибка семантического поиска: {e}")
        return jsonify({'error': 'Произошла ошибка при поиске'}), 500

@app.route('/api/semantic_status', methods=['GET'])
def semantic_status():
    """Получение статистики семантического поиска"""
    try:
        if not semantic_service:
            return jsonify({'status': 'unavailable'})
        
        stats = semantic_service.get_search_statistics()
        return jsonify(stats)
        
    except Exception as e:
        logging.error(f"Ошибка получения статистики: {e}")
        return jsonify({'error': 'Ошибка получения статистики'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
