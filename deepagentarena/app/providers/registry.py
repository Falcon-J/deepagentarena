from app.domain import ProviderName
from app.providers.base import MarketDataProvider
from app.providers.live import AlphaVantageProvider, TwelveDataProvider
from app.providers.synthetic import SyntheticMarketDataProvider


PROVIDERS: dict[ProviderName, MarketDataProvider] = {
    ProviderName.SYNTHETIC: SyntheticMarketDataProvider(),
    ProviderName.ALPHA_VANTAGE: AlphaVantageProvider(),
    ProviderName.TWELVE_DATA: TwelveDataProvider(),
}
