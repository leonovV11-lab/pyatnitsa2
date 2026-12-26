# Пятница · проверка 42 пунктов

[Итоги и порядок воспроизведения](V3_FINDINGS.md) · [Недельные суммы](pressure_weeks.csv) · [Показатели всех сценариев](pressure_evidence.json)

Это карта замечаний из диагностики 25 декабря 2026 года. Номера сохранены.
Статус «Код» означает, что изменённое поведение проверено локально, без выкладки.
«Проверено» означает, что проведён измеримый эксперимент или разложение результата.
«Частично» указывает оставшуюся зависимость или границу измерения.
«Открыто» означает, что поставленная исследовательская цель провалилась.

| В коде | Проведено измерение | Частично | Открыто |
|---:|---:|---:|---:|
| 14 | 7 | 17 | 4 |

Ни одно число в этой таблице не является долей выигрышных сделок. Реальных операций в проверке нет.

Проверены также [отскок на 391 паре](CROSSSPOT_RESULTS.md) и [продолжение роста на 395 парах](RADAR_RESULTS.md). Открытые задачи 29, 31, 32 и 36 касаются направления, вероятностей, ранжирования и самой цели доходности.

## Сессия и доступность

### 1. Поиск входов не доходил до биржи

**Код** · Статусы различают отсутствие сессии, выбор биржи, настройки, остановку и истечение срока. В сводке показано московское время прохода. Сессия без подтверждения не стартует автоматически.

[news_live](news_live.py) · [live_session](live_session.py) · [test_live_session](tests/test_live_session.py) · [test_news_live](tests/test_news_live.py)

### 2. Старт диалога и старт поиска разделены

**Код** · Записываются обезличенные переходы, время запуска и итог подтверждения. В `/status` видны этап настройки и состояние доставки.

[live_session_assistant](live_session_assistant.py) · [live_session](live_session.py) · [test_live_session_assistant](tests/test_live_session_assistant.py)

### 3. У приёма команд Telegram случались сбои

**Частично** · Опрос повторяется после сетевых отказов и ограничения частоты. Отмечаются очередь, обработка и возраст команды без текста чата. Нет измерений доступности на реальном Telegram после правок. Устранены потеря свежего наблюдения во время минутной паузы, сброс новой подписки старым ответом и применение отложенных команд вне времени действующей сессии. При разрыве котировок старое наблюдение удаляется. Отправка на сервере не проверялась.

[live_reply_worker](live_reply_worker.py) · [live_market_radar](live_market_radar.py) · [test_live_reply_worker](tests/test_live_reply_worker.py) · [test_radar_alerts](tests/test_radar_alerts.py)

### 4. Процесс может продолжать работу после остановки приёма команд

**Код** · Перед созданием карточки сессии проверяется последняя завершённая выборка Telegram. После 60 секунд без успеха или завершения приёмника остаются наблюдения. Контроль выходов не останавливается.

[live_reply_worker](live_reply_worker.py) · [news_live](news_live.py) · [test_session_liveness](tests/test_session_liveness.py)

### 5. На сервере и в исследовании действуют разные правила

**Частично** · Один расчёт признаков V3 для симулятора и наблюдений, маркировка режима и версии. Офлайн повторно вызываются функции проверки цены и размера. Полного совпадения с запущенной командой Railway нет. Дополнительные стратегии и радар в исследовательской ветке. На рабочую ветку Railway эти правила не переносились.

[pressure_policy](pressure_policy.py) · [live_pressure_watch](live_pressure_watch.py) · [research_handler_replay](research_handler_replay.py) · [research_radar_study](research_radar_study.py) · [test_live_pressure_watch](tests/test_live_pressure_watch.py) · [test_handler_replay](tests/test_handler_replay.py) · [test_radar_forward](tests/test_radar_forward.py)

### 6. Рабочая цель осталась дневной

**Частично** · Ветка с недельным отчётом учитывает московские границы и оценку открытых позиций. Потоки и обязательства учитываются отдельным импортом. Для текущего счёта полного архива нет. Рабочий сервер не переключён. В симуляциях цель считается от всего капитала в первый момент недели. У контрольных режимов тоже нет ни одной недели от +5% при базовых затратах.

[live_position_report](live_position_report.py) · [live_weekly_equity](live_weekly_equity.py) · [weekly_goal](weekly_goal.py) · [research_crossspot_book](research_crossspot_book.py) · [research_radar_book](research_radar_book.py) · [test_live_position_report](tests/test_live_position_report.py) · [test_live_weekly_equity](tests/test_live_weekly_equity.py) · [test_crossspot_book](tests/test_crossspot_book.py) · [test_radar_audit](tests/test_radar_audit.py)


## Отбор, методы и официальные новости

### 7. Полный список пар обрабатывается частями

**Код** · Во время активной сессии с общим обзором доступные двусторонние котировки запрашиваются единым срезом с интервалом около пяти секунд. При сбоях частота снижается. Подробная проверка графиков остаётся ограниченной по числу запросов. Несопоставимые пары больше не занимают первые три места приоритетной проверки. В исторической проверке отскока единая шкала для 391 пары, в следующей проверке для 395.

[market_sweep](market_sweep.py) · [live_ccxt_market](live_ccxt_market.py) · [research_pressure_model](research_pressure_model.py) · [live_market_radar](live_market_radar.py) · [research_crossspot_study](research_crossspot_study.py) · [research_radar_events](research_radar_events.py) · [test_market_sweep](tests/test_market_sweep.py) · [test_live_ccxt_market](tests/test_live_ccxt_market.py) · [test_pressure_model](tests/test_pressure_model.py) · [test_live_market_radar](tests/test_live_market_radar.py) · [test_market_radar_session](tests/test_market_radar_session.py) · [test_crossspot_study](tests/test_crossspot_study.py) · [test_radar_forward](tests/test_radar_forward.py)

### 8. Запись в каталоге не гарантирует допуск пары

**Код** · Разделены каталог, пары с ориентиром, BTC-котировка и доступные свечи. В проверке альтернативный ориентир из остальных монет дал −77,27% без фильтра ожидания. Радар отбрасывает некорректные, дублирующиеся, устаревшие котировки и показывает фактический охват. В новом пятинедельном периоде из 395 присутствующих пар одновременно сопоставимы медианно 299, максимум 388.

[market_sweep](market_sweep.py) · [research_pressure_model](research_pressure_model.py) · [research_pressure_study](research_pressure_study.py) · [market](market.py) · [live_market_radar](live_market_radar.py) · [research_radar_events](research_radar_events.py) · [test_market_sweep](tests/test_market_sweep.py) · [test_pressure_study](tests/test_pressure_study.py) · [test_market_radar_session](tests/test_market_radar_session.py) · [test_radar_forward](tests/test_radar_forward.py)

### 9. Базовая стратегия видит уже начавшийся рост

**Проверено** · Новое правило ищет рост оборота и сжатие диапазона до обязательного пробоя. Протестированы тренд, задержка и пять исключений признаков. Простая трендовая проверка дала −93,81%. Отдельно проверены разворот потока при отставании и продолжение уже замеченного роста. В обоих опытах на Binance не было ни одного допуска.

[pressure_policy](pressure_policy.py) · [research_pressure_study](research_pressure_study.py) · [research_crossspot_signals](research_crossspot_signals.py) · [research_radar_events](research_radar_events.py) · [test_pressure_policy](tests/test_pressure_policy.py) · [test_pressure_study](tests/test_pressure_study.py) · [test_crossspot_signals](tests/test_crossspot_signals.py) · [test_radar_forward](tests/test_radar_forward.py)

### 10. Ранний анализ и арена не отбирают рабочие карточки

**Частично** · V3 фиксирует доступные признаки до оценки через шесть часов. Для ранней модели и арены добавлено сравнение с базой на одинаковых случаях, включая пропуски. Нет полного архива их парных прогнозов.

[live_pressure_watch](live_pressure_watch.py) · [research_review_value](research_review_value.py) · [test_live_pressure_watch](tests/test_live_pressure_watch.py) · [test_review_value](tests/test_review_value.py)

### 11. Финальная проверка 50 ролями здесь выключена

**Частично** · Проверка вклада 50 ролей учитывает полноту, стоимость и задержку решения. На неполных парах прирост не вычисляется. Платные запросы не выполнялись. Доказательства пользы и допуска в рабочий отбор нет.

[research_review_value](research_review_value.py) · [news_agent_team](news_agent_team.py) · [test_review_value](tests/test_review_value.py)

### 12. Новостной охват ограничен конкретными источниками и шаблонами

**Частично** · Прямые упоминания повышают приоритет проверки. Учитываются первоисточник и момент, когда событие известно. Только 13 заявлений FOMC с подтверждённым временем использованы в годовом эксперименте, из них 8 в периоде оценки.

[official_news](official_news.py) · [news_journal](news_journal.py) · [research_headline_controls](research_headline_controls.py) · [test_headline_assets](tests/test_headline_assets.py) · [test_research_headline_controls](tests/test_research_headline_controls.py)

### 13. Источник энергетических новостей EIA почти всегда отвечал отказом

**Частично** · Добавлены повторные проверки с интервалами, возраст материалов и отдельная лента DOE. При диагностике 25 декабря 8 из 12 источников ответили успешно. EIA, NVIDIA и BLS ответили 403, ECB не ответил вовремя. Это разовый замер, доступность не гарантирована.

[official_news](official_news.py) · [news_live](news_live.py) · [test_official_news](tests/test_official_news.py)

### 14. Новостной сигнал тоже опирается на последовавший рост

**Частично** · Отделена реакция после публикации от прогноза. Предусмотрены сопоставимые монеты и предыдущие сутки при непрерывном покрытии. На 24 получасовых решениях в окнах FOMC был один кандидат с уже занятой позицией. Влияние фильтра оценить нельзя.

[research_headline_controls](research_headline_controls.py) · [research_pressure_model](research_pressure_model.py) · [test_research_headline_controls](tests/test_research_headline_controls.py) · [test_pressure_policy](tests/test_pressure_policy.py)

### 15. Слабая история понижает место, но сохраняет право на выдачу

**Код** · В аналитической сессии слабая либо неизвестная история остаётся в наблюдениях. В `/watch` они отделены от PnL. Без положительной подтверждённой истории покупок новых карточек сессии может не быть. Публичный режим вне сессии не рассчитывает размер позиции. В обеих проверках Binance ноль допусков. Команды /radar и /radar_on отмечают движения как наблюдения. Обнаружение не отменяет проверку торговой истории.

[news_live](news_live.py) · [live_expectancy](live_expectancy.py) · [live_pressure_watch](live_pressure_watch.py) · [live_market_radar](live_market_radar.py) · [live_position_ops](live_position_ops.py) · [research_radar_book](research_radar_book.py) · [test_verified_issue](tests/test_verified_issue.py) · [test_watch_digest](tests/test_watch_digest.py) · [test_market_radar_session](tests/test_market_radar_session.py) · [test_radar_alerts](tests/test_radar_alerts.py) · [test_radar_forward](tests/test_radar_forward.py)

### 16. Одна идея может попасть в очередь дважды

**Код** · Отсев дублей в проходе и в транзакции SQLite для одного чата, сессии, площадки и пары при пересекающемся сроке. В карточке сохраняются ссылки на сопутствующие события.

[news_live](news_live.py) · [test_verified_issue](tests/test_verified_issue.py) · [test_live_position_ops](tests/test_live_position_ops.py)


## Вход, доставка и общий риск

### 17. После роста допустимая цена часто уже ниже рынка

**Проверено** · Отдельно записаны причина пропуска и цена после задержки. Из 107 входов вне коридора 45 вернулись к третьей минуте, 56 к пятой до касания стопа. Возврат позднее срока не превращается в покупку. В пятинедельной проверке 93 397 наблюдений вышли за допуск ±0,25% к моменту модельного входа через минуту.

[research_pressure_execution](research_pressure_execution.py) · [research_pressure_attribution](research_pressure_attribution.py) · [research_radar_events](research_radar_events.py) · [test_pressure_execution](tests/test_pressure_execution.py) · [test_pressure_attribution](tests/test_pressure_attribution.py) · [test_radar_forward](tests/test_radar_forward.py)

### 18. Красивое соотношение целей к стопу не учитывает частоту исходов

**Код** · Оценки выигрыша после расходов, вероятностей обеих целей и стопа строятся по исполненным наблюдениям с одинаковым весом дней. Сохранены отдельные факты исполнения. Исторические вероятности не объявлены шансом гарантированной сделки.

[pressure_policy](pressure_policy.py) · [research_pressure_model](research_pressure_model.py) · [live_expectancy](live_expectancy.py) · [test_pressure_policy](tests/test_pressure_policy.py) · [test_pressure_model](tests/test_pressure_model.py) · [test_live_expectancy](tests/test_live_expectancy.py)

### 19. Карточка устаревает во время ручного исполнения

**Частично** · Отражены срок действия, задержка доставки и повторная проверка цены. В историческом стрессе с тремя минутами реакции 1 603 входа, −78,40%. Реального распределения задержек пользователя нет. На одинаковых 76 887 наблюдениях Binance средний итог при задержках 0, 1 и 3 минуты составил −0,710%, −0,711% и −0,723%. Задержки заданы в опыте.

[live_delivery](live_delivery.py) · [live_telegram](live_telegram.py) · [research_pressure_execution](research_pressure_execution.py) · [research_radar_study](research_radar_study.py) · [test_live_delivery](tests/test_live_delivery.py) · [test_live_telegram](tests/test_live_telegram.py) · [test_pressure_execution](tests/test_pressure_execution.py) · [test_radar_forward](tests/test_radar_forward.py)

### 20. Счётчики выпуска и доставки могут расходиться

**Код** · Разнесены созданные, ожидающие, доставленные, неподтверждённые, отклонённые и просроченные карточки. Исправлен расход лимита. На 300 секунд максимум 30 доставленных или зарезервированных и 60 созданных, повторные запросы Telegram ограничены отдельно.

[news_live](news_live.py) · [live_delivery](live_delivery.py) · [test_verified_issue](tests/test_verified_issue.py) · [test_live_delivery](tests/test_live_delivery.py)

### 21. Получение карточки не подтверждает допустимый размер покупки

**Код** · Карточка сессии сообщает о необходимости проверки размера. При запросе проверяются доступность, шаг, глубина и резервы, сохраняются время расчёта и отказ. Количество без данных не выдаётся.

[live_position_ops](live_position_ops.py) · [live_telegram](live_telegram.py) · [live_checked_plan](live_checked_plan.py) · [test_live_position_ops](tests/test_live_position_ops.py) · [test_live_telegram](tests/test_live_telegram.py)

### 22. Одинаковый доступ к счёту на разных биржах отсутствует

**Частично** · Публичный рынок, чтение, проверенные остатки и сверка показываются раздельно. При отсутствии чтения скрывается привязка. Полноценные интерфейсы учёта доступны для OKX и Binance, доступ к реальным счетам не проверялся.

[live_telegram](live_telegram.py) · [live_position_ops](live_position_ops.py) · [live_venue_readers](live_venue_readers.py) · [test_live_position_ops](tests/test_live_position_ops.py) · [test_live_telegram](tests/test_live_telegram.py)

### 23. Сбой поиска покупок совместим со свежей успешной сверкой

**Код** · Сбой поиска покупок отмечается как неполная сверка. Пустое состояние 0/0 само по себе не подтверждает доход. Нужны результаты чтения и подтверждение последней продажи.

[live_position_ops](live_position_ops.py) · [live_position_report](live_position_report.py) · [test_live_position_ops](tests/test_live_position_ops.py) · [test_live_position_report](tests/test_live_position_report.py)

### 24. Автопривязка покупки работает в ограниченном окне

**Частично** · Сохраняется прогресс дочитывания покупок. Недоступность старого окна не блокирует свежие покупки. Для неоднозначной привязки требуется ручное решение. Срок хранения истории задаёт сама площадка.

[live_position_ops](live_position_ops.py) · [test_live_position_ops](tests/test_live_position_ops.py)

### 25. Стоп на карточке не гарантирует продажу по указанной цене

**Частично** · Записываются интервалы до обнаружения, уведомления и первой продажи. В модели при одновременном касании первым считается стоп, проскок учитывается. Доставка не подтверждает прочтение или продажу.

[live_position_ops](live_position_ops.py) · [research_pressure_execution](research_pressure_execution.py) · [test_live_position_ops](tests/test_live_position_ops.py) · [test_pressure_execution](tests/test_pressure_execution.py)

### 26. Шестнадцать мест не означают независимость позиций

**Частично** · Общий предел 20% применён к одному активу и одному событию при расчёте размера. Учитываются резервы и частичные исполнения. В модели общий бюджет, риск и до двух одновременных новых входов. Нет полной матрицы межбиржевых корреляций. Добавлена проверка общего снижения на 5% с учётом зарезервированных сумм и остатка дневного лимита. В исходном контроле V3 такой шок превышал бы 1,5% в 59 427 минутах. Корреляции и неизвестная стоимость части внешних активов полностью не восстановлены.

[live_account_risk](live_account_risk.py) · [live_position_ops](live_position_ops.py) · [research_pressure_book](research_pressure_book.py) · [research_pressure_capacity](research_pressure_capacity.py) · [research_radar_book](research_radar_book.py) · [test_live_account_risk](tests/test_live_account_risk.py) · [test_pressure_book](tests/test_pressure_book.py) · [test_pressure_capacity](tests/test_pressure_capacity.py) · [test_radar_forward](tests/test_radar_forward.py)

### 27. В отчётах используются разные наборы сделок

**Частично** · Изменение полного капитала с поправкой на потоки, привязанный PnL и модель разделены в локальном отчёте. Импорт не создаёт отсутствующие снимки и не суммирует эти ряды.

[live_weekly_equity](live_weekly_equity.py) · [live_position_report](live_position_report.py) · [test_live_weekly_equity](tests/test_live_weekly_equity.py) · [test_live_position_report](tests/test_live_position_report.py)

### 28. Цена и качество данных зависят от площадки

**Код** · Оценка остатков требует полной глубины и актуальной метки. Видны источник времени и полнота. Неполная оценка не подменяется нулевой прибылью.

[live_position_report](live_position_report.py) · [live_position_ops](live_position_ops.py) · [market_sweep](market_sweep.py) · [test_live_position_report](tests/test_live_position_report.py) · [test_market_sweep](tests/test_market_sweep.py)


## Прогнозы, издержки и проверка стратегии

### 29. Ошибка старой модели возникала уже в прогнозе цены

**Открыто** · Рост цены и чистый выигрыш теперь два разных прогноза. Для цены на 270 968 проверяемых строках оценка Брайера 0,25162 хуже постоянных 0,25 при 50%. Полезный прогноз направления не подтверждён. При проверке продолжения роста Binance ROC AUC для направления 0,525, на Bybit 0,511. Средняя точность не подтверждает способность надёжно выбрать растущую монету.

[research_pressure_model](research_pressure_model.py) · [research_pressure_metrics](research_pressure_metrics.py) · [research_radar_ranking](research_radar_ranking.py) · [test_pressure_metrics](tests/test_pressure_metrics.py) · [test_radar_ranking](tests/test_radar_ranking.py)

### 30. Комиссии усиливают проблему, которая была и до них

**Проверено** · На одних и тех же исполнениях −52,32 USDT до затрат, комиссии 424,14, ценовые потери 318,10. Расходы усилили исходный минус. Отдельный прогон без издержек меняет состав покупок и не служит разложением. В контроле отскока Binance при неизменных количествах движение цены стоило 43,18 USDT, остальные издержки 482,79 USDT. При продолжении роста Binance до затрат −6,03 USDT, после −362,59 USDT.

[research_pressure_attribution](research_pressure_attribution.py) · [research_pressure_verify](research_pressure_verify.py) · [research_crossspot_verify](research_crossspot_verify.py) · [research_radar_audit](research_radar_audit.py) · [test_pressure_attribution](tests/test_pressure_attribution.py) · [test_pressure_verify](tests/test_pressure_verify.py) · [test_crossspot_verify](tests/test_crossspot_verify.py) · [test_radar_audit](tests/test_radar_audit.py)

### 31. Поправка вероятностей помогла частично

**Открыто** · На 1 742 покупках варианта без фильтра средний прогноз выигрыша 24,09%, факт 24,51%. На 2 148 сопоставимых исходах Брайер модели 0,18717 против 0,18645 у исторической частоты. Среднее сходится, различение исходов не улучшилось. Для 150 418 отдельных наблюдений продолжения на Binance оценка чистого выигрыша 9,32%, факт 10,47%. На Bybit для 12 952 исходов с прогнозом 5,91% и 7,00%. У основных портфелей нет исполненных сделок, точность их покупок неизвестна.

[research_pressure_metrics](research_pressure_metrics.py) · [research_pressure_attribution](research_pressure_attribution.py) · [research_radar_study](research_radar_study.py) · [research_radar_verify](research_radar_verify.py) · [test_pressure_metrics](tests/test_pressure_metrics.py) · [test_pressure_attribution](tests/test_pressure_attribution.py) · [test_radar_verify](tests/test_radar_verify.py)

### 32. Итоговый рейтинг слабо различает будущую доходность

**Открыто** · В 359 одновременных наборах исполнимых идей первый по рейтингу уступил последнему на 0,039 п. п. в среднем. Портфель с обратным ранжированием потерял 79,54%. Прибыльной сортировки не установлено. На 12 188 сопоставимых минутах продолжения Binance первый кандидат дал в среднем −0,718%, альтернативы −0,709%. Заменять пропущенного лидера по известному исходу запрещено.

[research_pressure_attribution](research_pressure_attribution.py) · [research_pressure_study](research_pressure_study.py) · [research_radar_ranking](research_radar_ranking.py) · [test_pressure_attribution](tests/test_pressure_attribution.py) · [test_radar_ranking](tests/test_radar_ranking.py)

### 33. Входы почти исчезли после фильтра ожидания

**Проверено** · В 2 281 случае нет положительного ожидания с запасом, 53 случая с малой выборкой, 3 у границы теста. Ни одна из 208 оценок среднего по режимам и неделям не положительна. У отскока все 448 скорректированных ожиданий отрицательны. На следующих пяти неделях в опыте с продолжением не прошло ни одно из 280 условий по группе и дню.

[pressure_policy](pressure_policy.py) · [research_pressure_model](research_pressure_model.py) · [research_pressure_book](research_pressure_book.py) · [research_crossspot_rebuild](research_crossspot_rebuild.py) · [research_radar_events](research_radar_events.py) · [test_pressure_policy](tests/test_pressure_policy.py) · [test_pressure_book](tests/test_pressure_book.py) · [test_crossspot_rebuild](tests/test_crossspot_rebuild.py) · [test_radar_forward](tests/test_radar_forward.py)

### 34. 27 разрешений означали только семь уникальных идей

**Код** · Дубликаты по времени и активу запрещены. 2 337 технических кандидатов соответствуют 1 809 моментам. В портфеле без фильтра 1 742 покупки в 1 482 момента. Общие факторы сохраняются, это не число независимых экспериментов. В исследовании уведомлений применено первое достижение порога после паузы и шесть минут между повторами по одной паре. На Binance 300 535 пересечений дали 243 959 наблюдений.

[research_pressure_model](research_pressure_model.py) · [research_pressure_book](research_pressure_book.py) · [research_radar_events](research_radar_events.py) · [test_pressure_model](tests/test_pressure_model.py) · [test_pressure_book](tests/test_pressure_book.py) · [test_radar_forward](tests/test_radar_forward.py)

### 35. Последние 82 недели подряд прошли без покупки

**Проверено** · Измеряется длина серии без покупок. У основной модели все 52 недели без входов. Сохранены 2 202 индивидуально исполнимых исхода до ограничений общего счёта. При проверке движения за следующие пять минут на Bybit 13 из 52 недель в контроле прошли без покупок. Оставшиеся 39 убыточны.

[research_pressure_metrics](research_pressure_metrics.py) · [research_pressure_study](research_pressure_study.py) · [research_radar_book](research_radar_book.py) · [test_pressure_metrics](tests/test_pressure_metrics.py) · [test_radar_audit](tests/test_radar_audit.py)

### 36. Масштаб допущенных движений не покрывал цель

**Открыто** · Лучший итог недели с базовыми расходами без допуска по ожиданию +1,95%. Во всех 52 неделях ниже +5%. Достижимость требуемой доходности не показана. Увеличения риска ради цели нет. Даже завышенная граница с идеально известными исходами V3 ниже +5% в 51 неделе из 52. У отскока на Binance 0 из 8 недель, у продолжения 0 из 5. Гарантировать прибыль нельзя.

[research_pressure_book](research_pressure_book.py) · [research_pressure_metrics](research_pressure_metrics.py) · [research_pressure_capacity](research_pressure_capacity.py) · [research_radar_book](research_radar_book.py) · [test_pressure_book](tests/test_pressure_book.py) · [test_pressure_metrics](tests/test_pressure_metrics.py) · [test_pressure_capacity](tests/test_pressure_capacity.py) · [test_radar_forward](tests/test_radar_forward.py)

### 37. Счёт в плюсе благодаря одной покупке

**Проверено** · В портфеле без фильтра средняя занятость 12,42%, максимальная 68,43%. Все 16 пар дали отрицательный суммарный вклад. После вычитания вклада самой прибыльной сделки остаётся −797,56 USDT.

[research_pressure_metrics](research_pressure_metrics.py) · [research_pressure_attribution](research_pressure_attribution.py) · [test_pressure_metrics](tests/test_pressure_metrics.py) · [test_pressure_attribution](tests/test_pressure_attribution.py)

### 38. Увеличение числа сделок не устранило отрицательный результат

**Проверено** · Без фильтра 1 прибыльная и 51 убыточная неделя, пиковая просадка 79,53%. Изменение числа входов между контрольными вариантами не подтвердило устойчивой прибыли. Отдельные контроли дали −52,60% на 1 979 покупках, −36,26% на 1 406 покупках и −83,32% на 4 531 покупке. Периоды и способы отбора различаются.

[research_pressure_book](research_pressure_book.py) · [research_pressure_study](research_pressure_study.py) · [research_crossspot_selection](research_crossspot_selection.py) · [research_radar_audit](research_radar_audit.py) · [test_pressure_book](tests/test_pressure_book.py) · [test_pressure_study](tests/test_pressure_study.py) · [test_crossspot_selection](tests/test_crossspot_selection.py) · [test_radar_audit](tests/test_radar_audit.py)

### 39. Внутридневные эксперименты не дали доказательства преимущества

**Частично** · Обработчик воспроизводит штатную проверку цены, размера и глубины на сохранённых входах. Проверен синтетически. Полного реального журнала решений и стаканов не было. Старые опыты не сложены с V3. Для одних и тех же входов дополнительно проверены задержки и ставки затрат. Стакан, фактический объём исполнения и расписание ручной реакции в истории отсутствуют.

[research_handler_replay](research_handler_replay.py) · [research_radar_study](research_radar_study.py) · [test_handler_replay](tests/test_handler_replay.py) · [test_radar_forward](tests/test_radar_forward.py)

### 40. Повторный выбор победителей повышает риск подгонки

**Код** · До просмотра итогов закреплены условие провала, расчёт и сравнения. Сохранены все 18 вариантов, без переключения на победителя. Префиксная проверка совпала по 139 584 строкам. Ретроспективные разборы не меняют модель. Перед загрузкой декабря закреплены отдельные правила проверки продолжения. Все результаты оставлены в отчёте. На границе отскока исправлена одна минута, денежный результат совпал.

[research_pressure_verify](research_pressure_verify.py) · [research_pressure_study](research_pressure_study.py) · [research_crossspot_signals](research_crossspot_signals.py) · [research_radar_study](research_radar_study.py) · [test_pressure_verify](tests/test_pressure_verify.py) · [test_pressure_study](tests/test_pressure_study.py) · [test_crossspot_signals](tests/test_crossspot_signals.py) · [test_radar_verify](tests/test_radar_verify.py)

### 41. Новые активы не создали независимого будущего периода

**Частично** · Дата и источник частично перекрываются с V2. Отдельный более поздний фрагмент 21–25 декабря содержит 3 840 строк. Без фильтра 18 покупок, −1,42%. Это пять суток, не независимый год и не 53-я неделя. Оценки Binance идут последовательно. Декабрь загружен после фиксации второго протокола. Это не новый независимый будущий рынок. Оба расчёта Bybit используют тот же календарный год данных.

[research_pressure_transfer](research_pressure_transfer.py) · [research_pressure_fetch](research_pressure_fetch.py) · [research_radar_data](research_radar_data.py) · [test_pressure_book](tests/test_pressure_book.py) · [test_pressure_data](tests/test_pressure_data.py) · [test_radar_forward](tests/test_radar_forward.py)

### 42. Модель исполнения не воспроизводит человеческую торговлю

**Частично** · Минутный путь, две доли, реакция с задержкой, пропуски, стоп, худшая цена и издержки учитываются раздельно. Результат сверен по денежным потокам. Реальные задержки, очередь в стакане, отмены и ручное исполнение свечами не подтверждаются. В сверке продолжения восстановлены 787 065 путей при трёх задержках и не разрешено повторное расходование выручки в ту же минуту. Минутные свечи не восстанавливают пятисекундные bid/ask.

[research_pressure_execution](research_pressure_execution.py) · [research_handler_replay](research_handler_replay.py) · [research_pressure_verify](research_pressure_verify.py) · [research_radar_audit](research_radar_audit.py) · [research_radar_verify](research_radar_verify.py) · [test_pressure_execution](tests/test_pressure_execution.py) · [test_handler_replay](tests/test_handler_replay.py) · [test_pressure_verify](tests/test_pressure_verify.py) · [test_radar_audit](tests/test_radar_audit.py) · [test_radar_verify](tests/test_radar_verify.py)
